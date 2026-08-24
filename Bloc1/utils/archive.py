"""Décompression en flux des archives ZIP."""

from pathlib import Path
import shutil
import zipfile


def normalise_name(name: str) -> str:
    return Path(name.strip()).name.strip()


def extract_single_file(
    archive_path: Path,
    destination: Path,
    extensions: tuple[str, ...],
) -> Path:
    """Extrait le seul fichier correspondant aux extensions attendues."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = tuple(extension.lower() for extension in extensions)

    with zipfile.ZipFile(archive_path) as archive:
        members = [
            member
            for member in archive.namelist()
            if normalise_name(member).lower().endswith(expected)
        ]
        if len(members) != 1:
            raise ValueError(
                f"Un seul fichier {extensions} était attendu dans "
                f"{archive_path.name}. Détectés : {members}"
            )

        with archive.open(members[0]) as source, destination.open("wb") as target:
            shutil.copyfileobj(source, target, length=8 * 1024 * 1024)

    return destination
