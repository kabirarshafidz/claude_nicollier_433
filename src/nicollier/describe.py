"""Helpers for writing and scoring catalogue descriptions of segments."""

from __future__ import annotations

import io
import json
import re

import numpy as np
from PIL import Image

LANG_NAMES = {"fr": "French", "de": "German", "en": "English", "it": "Italian", "es": "Spanish", "ru": "Russian"}
_LANG_RE = re.compile(r"\bin (French|German|English|Italian|Spanish|Russian)\b", re.IGNORECASE)
_QUOTED_RE = re.compile(r'"([^"]{3,})"|«\s*([^»]{3,}?)\s*»|“([^”]{3,})”')


def segment_images(key: dict, start: float, end: float, k: int = 4, max_side: int = 448) -> list[Image.Image]:
    """``k`` keyframes evenly spread over [start, end) (the nearest one if none inside)."""
    times = key["times"]
    inside = np.flatnonzero((times >= start) & (times < end))
    if len(inside) == 0:
        inside = np.array([int(np.argmin(np.abs(times - (start + end) / 2)))])
    picks = inside[np.unique(np.linspace(0, len(inside) - 1, min(k, len(inside))).round().astype(int))]
    images = []
    for i in picks:
        blob = key["jpeg"][key["offsets"][i] : key["offsets"][i + 1]].tobytes()
        image = Image.open(io.BytesIO(blob)).convert("RGB")
        image.thumbnail((max_side, max_side))
        images.append(image)
    return images


def segment_transcript(rows: list[dict], start: float, end: float, max_words: int = 120) -> tuple[str, str]:
    """Speech inside the segment (truncated) and its dominant language code."""
    parts, lang_time = [], {}
    for r in rows:
        overlap = min(end, r["end"]) - max(start, r["start"])
        if overlap > 0:
            parts.append(r["text"])
            lang_time[r["lang"]] = lang_time.get(r["lang"], 0.0) + overlap
    words = " ".join(parts).split()
    text = " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
    lang = max(lang_time, key=lang_time.get) if lang_time else ""
    return text, lang


def parse_json_answer(text: str) -> dict[str, str]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            return {"en": str(data.get("en", "")).strip(), "fr": str(data.get("fr", "")).strip()}
        except json.JSONDecodeError:
            pass
    return {"en": text.strip(), "fr": ""}


def quoted_titles(text: str) -> list[str]:
    return [next(g for g in m.groups() if g) for m in _QUOTED_RE.finditer(text)]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def title_found(reference: str, generated: str) -> bool | None:
    """Is the first quoted title of the reference present in the generated text? None if no title."""
    titles = quoted_titles(reference)
    if not titles:
        return None
    return _norm(titles[0]) in _norm(generated)


def language_mentioned(reference_en: str, generated_en: str) -> bool | None:
    """Same spoken language mentioned ("in German")? None if the reference mentions none."""
    ref = _LANG_RE.search(reference_en)
    if not ref:
        return None
    gen = _LANG_RE.search(generated_en)
    return bool(gen) and gen.group(1).lower() == ref.group(1).lower()


# --- structured descriptions: the VLM extracts fields, the code writes the sentence ---

LANG_NAMES_FR = {"fr": "français", "de": "allemand", "en": "anglais", "it": "italien", "es": "espagnol", "ru": "russe"}
FIELDS = ("what_en", "what_fr", "title", "producer", "year")


def speech_fraction(rows: list[dict], start: float, end: float) -> float:
    """Share of [start, end) covered by speech chunks."""
    total = sum(max(0.0, min(end, r["end"]) - max(start, r["start"])) for r in rows)
    return total / max(end - start, 1e-6)


def parse_fields(text: str) -> dict[str, str]:
    """Fields of a JSON answer; missing or unparsable fields are empty strings."""
    fields = dict.fromkeys(FIELDS, "")
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            for key in FIELDS:
                value = data.get(key, "")
                fields[key] = "" if value is None else str(value).strip()
        except json.JSONDecodeError:
            pass
    year = re.search(r"\b(1[89]\d\d|20\d\d)\b", fields["year"])
    fields["year"] = year.group(1) if year else ""
    for key in ("title", "producer"):
        fields[key] = fields[key].strip(' "«»“”')
        if fields[key].lower() in ("none", "unknown", "n/a"):
            fields[key] = ""
    return fields


def compose_description(fields: dict[str, str], lang: str = "") -> dict[str, str]:
    """Archivists' template: '<what>[ in <language>]. "<TITLE>", prod. <producer>. <year>.'"""
    out = {}
    for code, names, key, prefix in (("en", LANG_NAMES, "what_en", "in"), ("fr", LANG_NAMES_FR, "what_fr", "en")):
        what = fields.get(key, "").strip().rstrip(".")
        if lang in names:
            what = f"{what} {prefix} {names[lang]}".strip()
        parts = [f"{what}." if what else ""]
        if fields.get("title"):
            producer = f", prod. {fields['producer']}." if fields.get("producer") else "."
            parts.append(f'"{fields["title"]}"{producer}')
        elif fields.get("producer"):
            parts.append(f"Prod. {fields['producer']}.")
        if fields.get("year"):
            parts.append(f"{fields['year']}.")
        out[code] = " ".join(p for p in parts if p)
    return out


_YEAR_RE = re.compile(r"\b(1[89]\d\d|20\d\d)\b")


def years(text: str) -> set[str]:
    return set(_YEAR_RE.findall(text))


def title_correct(reference: str, generated: str) -> bool | None:
    """Precision of titles: None if the generated text states no quoted title,
    else whether the reference's title is the one stated."""
    if not quoted_titles(generated):
        return None
    return bool(title_found(reference, generated))


def year_scores(reference: str, generated: str) -> tuple[bool | None, bool | None]:
    """(recall item, precision item) of years; None when not applicable."""
    ref, gen = years(reference), years(generated)
    recall = bool(ref & gen) if ref else None
    precision = gen <= ref if gen else None
    return recall, precision


_PROD_RE = re.compile(r"prod\.\s*([^.]+)\.", re.IGNORECASE)


def producer_scores(reference: str, generated: str) -> tuple[bool | None, bool | None]:
    """(recall item, precision item) of the producer named after "prod."."""
    ref, gen = _PROD_RE.search(reference), _PROD_RE.search(generated)
    same = bool(ref and gen) and _norm(ref.group(1)) == _norm(gen.group(1))
    return (same if ref else None), (same if gen else None)


_LANG_PHRASE = re.compile(r"\s+(in|en)\s+(French|German|English|Italian|Spanish|Russian|français|allemand|anglais|"
                          r"italien|espagnol|russe)\b", re.IGNORECASE)


def what_part(description: str) -> str:
    """The "what happens" part of an archivist's description: the text before
    the quoted title (or the first sentence), without language or year."""
    match = re.match(r'^\s*([^"«“]*?)\s*["«“]', description)
    what = match.group(1) if match else description.split(". ")[0]
    what = _LANG_PHRASE.sub("", what)
    what = _YEAR_RE.sub("", what)
    return re.sub(r"\s+", " ", what).strip(" .,;")
