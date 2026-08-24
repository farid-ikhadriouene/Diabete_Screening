"""Préparation linguistique dédiée au GAN séquentiel du Bloc 4.

Le pipeline principal de sentiment conserve son nettoyage historique. Ce module
est volontairement séparé : le SeqGAN a besoin de ponctuation pour extraire de
vraies phrases courtes avant tokenisation.

La version V4 ajoute un filtrage métier léger : le corpus adversarial est formé
de phrases courtes, autonomes et directement liées à un médicament, au diabète
ou à une expérience de traitement. Le filtrage ne réécrit jamais les sorties du
GAN ; il améliore uniquement la qualité des données d'entraînement.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterable

TOKEN_PATTERN = re.compile(r"\b[a-z]+(?:'[a-z]+)?\b")
SENTENCE_SPLIT_PATTERN = re.compile(r"[.!?;]+|\n+")
CLAUSE_SPLIT_PATTERN = re.compile(r"[,]+")
ALLOWED_SINGLE_CHARACTER_TOKENS = {"a", "i"}

# Contractions fréquentes dans les avis anglophones. Les formes sont développées
# avant le nettoyage afin d'éviter les artefacts "ve", "don", "didn", "t", etc.
CONTRACTION_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, flags=re.IGNORECASE), replacement)
    for pattern, replacement in (
        (r"\bi['’]m\b", "i am"),
        (r"\bi['’]ve\b", "i have"),
        (r"\bi['’]ll\b", "i will"),
        (r"\bi['’]d\b", "i would"),
        (r"\bdon['’]t\b", "do not"),
        (r"\bdoesn['’]t\b", "does not"),
        (r"\bdidn['’]t\b", "did not"),
        (r"\bcan['’]t\b", "cannot"),
        (r"\bcouldn['’]t\b", "could not"),
        (r"\bwouldn['’]t\b", "would not"),
        (r"\bshouldn['’]t\b", "should not"),
        (r"\bwon['’]t\b", "will not"),
        (r"\bwasn['’]t\b", "was not"),
        (r"\bweren['’]t\b", "were not"),
        (r"\bisn['’]t\b", "is not"),
        (r"\baren['’]t\b", "are not"),
        (r"\bhaven['’]t\b", "have not"),
        (r"\bhasn['’]t\b", "has not"),
        (r"\bhadn['’]t\b", "had not"),
        (r"\bit['’]s\b", "it is"),
        (r"\bthat['’]s\b", "that is"),
        (r"\bthere['’]s\b", "there is"),
        (r"\bwhat['’]s\b", "what is"),
        (r"\bthey['’]re\b", "they are"),
        (r"\bwe['’]re\b", "we are"),
        (r"\byou['’]re\b", "you are"),
        (r"\bthey['’]ve\b", "they have"),
        (r"\bwe['’]ve\b", "we have"),
        (r"\byou['’]ve\b", "you have"),
    )
)

# Termes qui rendent une phrase pertinente même si le nom du médicament n'est
# pas répété dans la phrase. La liste reste volontairement compacte et liée au
# cas d'usage : diabète, traitement, glycémie et effets ressentis.
DIABETES_DOMAIN_TERMS = {
    "diabetes",
    "diabetic",
    "glucose",
    "sugar",
    "sugars",
    "insulin",
    "a1c",
    "medication",
    "medicine",
    "drug",
    "dose",
    "doses",
    "injection",
    "injections",
    "treatment",
    "blood",
    "nausea",
    "nauseated",
    "sick",
    "tired",
    "cramps",
    "swelling",
    "headache",
    "headaches",
    "itching",
    "constipation",
    "weight",
    "effects",
    "effect",
}

EXPERIENCE_TERMS = {
    "started",
    "starting",
    "taking",
    "taken",
    "took",
    "using",
    "used",
    "worked",
    "works",
    "working",
    "helped",
    "helps",
    "lowered",
    "lowering",
    "reduced",
    "improved",
    "controlled",
    "control",
    "caused",
    "experienced",
    "felt",
    "feel",
    "lost",
    "gained",
    "dropped",
    "nausea",
    "nauseated",
    "sick",
    "tired",
    "pain",
    "cramps",
    "swelling",
    "headaches",
    "itching",
    "constipation",
    "effects",
    "effect",
    "weeks",
    "week",
    "months",
    "month",
    "days",
    "day",
    "years",
    "year",
}

# Les phrases finissant sur ces mots sont généralement des fragments tronqués
# ou dépendants du contexte précédent, donc peu utiles pour l'apprentissage.
DANGLING_END_TOKENS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "because",
    "but",
    "by",
    "for",
    "from",
    "if",
    "in",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}

DANGLING_START_TOKENS = {
    "and",
    "but",
    "because",
    "or",
    "so",
    "then",
    "while",
}

SUBJECT_OR_CONTEXT_TERMS = {
    "i",
    "it",
    "my",
    "this",
    "the",
    "medication",
    "medicine",
    "drug",
    "insulin",
}


def _remove_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def normalize_contractions(text: str) -> str:
    """Développe les contractions anglaises courantes sans supprimer la ponctuation."""
    if not isinstance(text, str):
        return ""

    normalized = html.unescape(text)
    normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")
    normalized = normalized.casefold()
    for pattern, replacement in CONTRACTION_RULES:
        normalized = pattern.sub(replacement, normalized)
    return normalized


def tokenize_seqgan_text(text: str) -> list[str]:
    """Tokenise en mots et retire les artefacts d'un seul caractère.

    Les tokens ``i`` et ``a`` sont conservés car ils sont des mots anglais
    légitimes. Les fragments provenant de formes comme ``5th`` ne sont pas
    conservés grâce aux frontières de mots du motif.
    """
    normalized = _remove_accents(str(text).casefold())
    tokens = TOKEN_PATTERN.findall(normalized)
    return [
        token
        for token in tokens
        if len(token) > 1 or token in ALLOWED_SINGLE_CHARACTER_TOKENS
    ]


def build_drug_terms(drug_names: Iterable[str]) -> set[str]:
    """Construit les tokens correspondant aux noms de médicaments du train."""
    terms: set[str] = set()
    for drug_name in drug_names:
        terms.update(tokenize_seqgan_text(str(drug_name)))
    return terms


def _clean_candidate(candidate: str) -> str:
    candidate = re.sub(r"https?://\S+|www\.\S+", " ", candidate)
    candidate = re.sub(r"<[^>]+>", " ", candidate)
    tokens = tokenize_seqgan_text(candidate)
    return " ".join(tokens)


def is_focused_medication_sentence(
    sentence: str,
    drug_terms: set[str] | None = None,
) -> bool:
    """Vérifie qu'une phrase est autonome et directement utile au cas diabète.

    Une phrase est retenue si elle contient un signal du domaine (nom de
    médicament, glycémie, traitement, diabète...) et un signal d'expérience
    patient, ou si elle mentionne explicitement un médicament et possède une
    structure minimale de phrase. Les débuts/fins clairement pendants sont
    rejetés afin de ne pas apprendre des fragments tels que ``... for``.
    """
    tokens = tokenize_seqgan_text(sentence)
    if not tokens:
        return False

    if tokens[0] in DANGLING_START_TOKENS or tokens[-1] in DANGLING_END_TOKENS:
        return False

    token_set = set(tokens)
    drug_terms = drug_terms or set()
    has_named_drug = bool(token_set & drug_terms)
    has_domain_term = bool(token_set & DIABETES_DOMAIN_TERMS)
    has_experience = bool(token_set & EXPERIENCE_TERMS)
    has_context = tokens[0] in SUBJECT_OR_CONTEXT_TERMS or bool(
        token_set & SUBJECT_OR_CONTEXT_TERMS
    )

    # Au moins trois mots de contenu évitent les phrases presque exclusivement
    # composées de mots-outils.
    content_tokens = [
        token
        for token in tokens
        if token not in DANGLING_END_TOKENS
        and token not in {"i", "it", "my", "this", "was", "is", "am", "have", "has"}
    ]
    if len(content_tokens) < 3:
        return False

    if has_named_drug:
        return has_context or has_experience

    return has_domain_term and has_experience


def extract_short_sentences(
    text: str,
    min_tokens: int,
    max_tokens: int,
) -> list[str]:
    """Extrait des phrases / propositions autonomes de longueur contrôlée.

    Une phrase trop longue n'est pas tronquée arbitrairement. On tente d'abord
    de la découper sur une virgule ; seules les unités comprises entre
    ``min_tokens`` et ``max_tokens`` sont conservées.
    """
    if max_tokens < min_tokens:
        raise ValueError("max_tokens doit être supérieur ou égal à min_tokens")

    normalized = normalize_contractions(text)
    normalized = re.sub(r"<br\s*/?>", ". ", normalized, flags=re.IGNORECASE)
    sentences: list[str] = []

    for sentence_candidate in SENTENCE_SPLIT_PATTERN.split(normalized):
        sentence_candidate = sentence_candidate.strip()
        if not sentence_candidate:
            continue

        cleaned = _clean_candidate(sentence_candidate)
        token_count = len(tokenize_seqgan_text(cleaned))
        if min_tokens <= token_count <= max_tokens:
            sentences.append(cleaned)
            continue

        if token_count > max_tokens:
            for clause_candidate in CLAUSE_SPLIT_PATTERN.split(sentence_candidate):
                cleaned_clause = _clean_candidate(clause_candidate)
                clause_count = len(tokenize_seqgan_text(cleaned_clause))
                if min_tokens <= clause_count <= max_tokens:
                    sentences.append(cleaned_clause)

    return sentences


def build_seqgan_corpus(
    reviews: list[str],
    min_tokens: int,
    max_tokens: int,
    drug_names: Iterable[str] | None = None,
    focused_only: bool = False,
) -> list[str]:
    """Construit un corpus dédupliqué de phrases courtes à partir du train seul.

    ``focused_only=True`` applique le filtre métier V4. La valeur par défaut
    reste ``False`` afin de conserver une fonction générique et facilement
    testable en dehors du pipeline final.
    """
    corpus: list[str] = []
    seen: set[str] = set()
    drug_terms = build_drug_terms(drug_names or [])

    for review in reviews:
        for sentence in extract_short_sentences(review, min_tokens, max_tokens):
            if focused_only and not is_focused_medication_sentence(sentence, drug_terms):
                continue
            key = sentence.casefold()
            if key and key not in seen:
                seen.add(key)
                corpus.append(sentence)

    return corpus


def summarize_corpus_filter(
    reviews: list[str],
    min_tokens: int,
    max_tokens: int,
    drug_names: Iterable[str],
) -> dict[str, int | float]:
    """Retourne des compteurs simples pour documenter le filtrage V4."""
    all_sentences = build_seqgan_corpus(
        reviews,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        focused_only=False,
    )
    focused_sentences = build_seqgan_corpus(
        reviews,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        drug_names=drug_names,
        focused_only=True,
    )
    total = len(all_sentences)
    kept = len(focused_sentences)
    return {
        "candidate_sentences": total,
        "focused_sentences": kept,
        "retention_rate": float(kept / total) if total else 0.0,
    }
