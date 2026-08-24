"""Client HTTP simple avec reprise sur erreur et téléchargement en flux."""

from hashlib import sha256
from pathlib import Path
import time
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import SETTINGS


class HttpClient:
    def __init__(self, logger) -> None:
        self.logger = logger
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": SETTINGS.http_user_agent})

        retry = Retry(
            total=SETTINGS.http_max_retries,
            connect=SETTINGS.http_max_retries,
            read=SETTINGS.http_max_retries,
            backoff_factor=1,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.mount("http://", HTTPAdapter(max_retries=retry))

    def can_fetch(self, url: str) -> bool:
        parsed = urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        parser = RobotFileParser()
        parser.set_url(robots_url)
        try:
            response = self.session.get(robots_url, timeout=min(15, SETTINGS.http_timeout))
            response.raise_for_status()
            parser.parse(response.text.splitlines())
            allowed = parser.can_fetch(SETTINGS.http_user_agent, url)
            self.logger.info("robots.txt vérifié pour %s : %s", url, allowed)
            return allowed
        except Exception as error:
            self.logger.warning("robots.txt non vérifiable : %s", error)
            return True

    def get_text(self, url: str) -> str:
        if not self.can_fetch(url):
            raise PermissionError(f"Collecte interdite par robots.txt : {url}")

        self.logger.info("Téléchargement de la page %s", url)
        response = self.session.get(url, timeout=SETTINGS.http_timeout)
        response.raise_for_status()
        time.sleep(SETTINGS.http_request_delay)
        return response.text

    def download(self, url: str, destination: Path) -> dict:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp_path = destination.with_suffix(destination.suffix + ".part")
        digest = sha256()
        size = 0

        self.logger.info("Téléchargement du fichier %s", url)
        try:
            with self.session.get(
                url,
                stream=True,
                timeout=SETTINGS.http_timeout,
            ) as response:
                response.raise_for_status()
                with temp_path.open("wb") as output:
                    for chunk in response.iter_content(
                        chunk_size=SETTINGS.download_chunk_size
                    ):
                        if not chunk:
                            continue
                        output.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
            temp_path.replace(destination)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

        time.sleep(SETTINGS.http_request_delay)
        self.logger.info("Fichier téléchargé : %s octets", size)
        return {
            "url": url,
            "filename": destination.name,
            "size_bytes": size,
            "sha256": digest.hexdigest(),
        }


def absolute_url(base_url: str, href: str) -> str:
    return urljoin(base_url, href)
