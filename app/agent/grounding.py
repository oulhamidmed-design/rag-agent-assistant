"""Deterministic checks that an answer is supported by the retrieved passages.

Why not ask the LLM? With a small local model (Llama 3.2 3B), a yes/no "is this answer
supported?" prompt answered "no" to every case we tried, true or false (3/6 on a
hand-made set). A rule-based check is fast, explainable and testable:

  * every number in the answer must appear in the passages with the same unit
    ("2 jours", "2,50 €", "14 caractères"): wrong figures are the most harmful mistake;
  * most content words of the answer must appear in the passages.
"""

import re
import unicodedata

# Short French function words and words the generator adds around any answer.
STOPWORDS = set(
    """
    avec dans donc elle elles être leur leurs mais même nous pour sans sont sous vous votre
    vos cette ces selon chaque peut peuvent doit doivent faut entre aussi plus moins tout
    tous toute toutes jusqu jusque ainsi alors après avant lors extrait extraits document
    documents source sources réponse information informations indique précise prévoit
    salarié salariés entreprise
    """.split()
)
NUMBER = re.compile(r"(\d+(?:[.,]\d+)?)\s*(\S*)")


def normalize(text: str) -> str:
    """Lowercase, drop citations [file.md] and markdown, unify spaces and decimal marks."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\[[^\]]*\.(?:md|pdf|txt)\]", " ", text)
    text = re.sub(r"[*_`«»\"]", " ", text)
    text = re.sub(r"(\d)\.(\d)", r"\1,\2", text)  # 2.50 -> 2,50
    text = re.sub(r"(\d)\s+(?=[€%])", r"\1", text)  # 2,50 € -> 2,50€
    return re.sub(r"\s+", " ", text).strip()


def number_facts(text: str) -> set[str]:
    """'2 jours par semaine' -> {'2 jour'}: each number with the start of its unit."""
    facts = set()
    for num, unit in NUMBER.findall(normalize(text)):
        unit = re.sub(r"\W+$", "", unit)[:4]
        facts.add(f"{num} {unit}".strip() if unit else num)
    return facts


def content_words(text: str) -> list[str]:
    words = re.findall(r"[a-zà-ÿ]{4,}", normalize(text))
    return [w for w in words if w not in STOPWORDS]


def is_grounded(answer: str, context: str, min_overlap: float = 0.6) -> bool:
    ctx = normalize(context)
    ctx_facts = number_facts(context)
    ctx_numbers = {f.split(" ")[0] for f in ctx_facts}
    for fact in number_facts(answer):
        # "2 jour" must be in the passages; a bare number only needs the number itself.
        # So "2 mois" is rejected when the passages say "2 jours".
        if fact not in ctx_facts and fact.split(" ")[0] not in ctx_numbers:
            return False
        if " " in fact and fact not in ctx_facts:
            return False
    words = content_words(answer)
    if not words:
        return True
    if number_facts(answer):
        # The key figures are already confirmed above: allow more rewording around them
        # ("longueur minimale de 14 caractères" for "au moins 14 caractères").
        min_overlap = min(min_overlap, 0.4)
    ctx_stems = {w[:5] for w in re.findall(r"[a-zà-ÿ]{4,}", ctx)}
    found = sum(w[:5] in ctx_stems for w in words)
    return found / len(words) >= min_overlap


REFUSAL = re.compile(
    r"(je n'ai pas trouvé|je ne trouve pas|ne (contiennent|contient|mentionnent|mentionne|précisent) pas"
    r"|aucune information|pas d'information|pas mentionné|pas précisé|je ne sais pas)"
)


def is_refusal(answer: str) -> bool:
    """The generator sometimes says 'not found' in its own words: detect it so the user gets
    the standard message (with the right contact) and the eval counts it as a refusal."""
    return bool(REFUSAL.search(normalize(answer).replace("’", "'")))


def contains_expected(answer: str, expected: str) -> bool:
    """Evaluation helper: does the answer state the expected fact?"""
    if normalize(expected) in normalize(answer):
        return True
    facts = number_facts(expected)
    if facts:
        answer_facts = number_facts(answer)
        return all(f in answer_facts or f.split(" ")[0] in answer_facts for f in facts)
    return all(w[:5] in {a[:5] for a in content_words(answer)} for w in content_words(expected))


def quote_in_passage(quote: str, passage: str, min_overlap: float = 0.8) -> bool:
    """Grade helper: the LLM copied a sentence; keep the passage only if that sentence is
    really in it (guards against the model inventing a 'quote')."""
    words = normalize(quote).split()
    if not words or words[0].startswith("aucun"):
        return False
    text = normalize(passage)
    return sum(w in text for w in words) / len(words) >= min_overlap
