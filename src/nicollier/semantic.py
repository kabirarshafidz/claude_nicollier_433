"""Semantic similarity of generated descriptions to the archivists' ones.

chrF counts shared character n-grams: a paraphrase scores low and wrong text
that reuses the archivists' wording scores high. Here both texts are embedded
with multilingual-E5 (the text model already used by the project) and
compared by cosine similarity.

Raw E5 cosines are high even for unrelated texts, so each generated
description is also compared with the reference of a segment drawn at random
from **another video** ("shuffled" pairs, fixed seed). The reported score is
rescaled between that floor and a perfect match (as in BERTScore's baseline
rescaling)::

    sem_resc = (sem - sem_shuf) / (1 - sem_shuf)

0 means no closer than a random pairing, 1 means identical embeddings.
Embeddings barely notice a wrong year or name: this score complements the
fact metrics of ``nicollier.describe``, it does not replace them.

The model is loaded lazily, so importing this module needs neither torch nor
transformers (unit tests inject a fake embedder).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np

TEXT_MODEL = "intfloat/multilingual-e5-base"
# E5 convention for symmetric similarity: the same "query: " prefix on both sides.
PREFIX = "query: "

Embedder = Callable[[Sequence[str]], np.ndarray]


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity of each row of ``a`` with the same row of ``b`` (0 for a zero vector)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"expected two matrices of the same shape, got {a.shape} and {b.shape}")
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(axis=1), norms, out=np.zeros(len(a)), where=norms > 0)


def cross_video_pairs(groups: Sequence, seed: int = 0) -> np.ndarray:
    """For each row, the index of a row drawn uniformly among the rows of the other groups (videos).

    Drawn with replacement: a strict permutation without within-group pairs does not exist when one
    group holds more than half of the rows. Deterministic for a given seed.
    """
    codes = np.unique(np.asarray(groups), return_inverse=True)[1].ravel()
    n = len(codes)
    if n == 0 or codes.max() == 0:
        raise ValueError("shuffled pairs need rows from at least two groups")
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    own_start, own_size = starts[codes], sizes[codes]
    draw = np.random.default_rng(seed).integers(0, n - own_size)
    # skip the block of the row's own group in the group-sorted order
    position = np.where(draw < own_start, draw, draw + own_size)
    return order[position]


def rescaled(sem: float, sem_shuf: float) -> float:
    """(sem - sem_shuf) / (1 - sem_shuf): 0 = random pairing level, 1 = identical."""
    if not sem_shuf < 1:
        raise ValueError(f"the shuffled floor must be below 1, got {sem_shuf}")
    return (sem - sem_shuf) / (1 - sem_shuf)


def pair_similarities(
    hyp_emb: np.ndarray, ref_emb: np.ndarray, groups: Sequence, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row cosine with the own reference, and with a reference of another video."""
    if len(groups) != len(hyp_emb):
        raise ValueError(f"{len(groups)} groups for {len(hyp_emb)} rows")
    sim = cosine_rows(hyp_emb, ref_emb)
    shuf = cosine_rows(hyp_emb, np.asarray(ref_emb)[cross_video_pairs(groups, seed)])
    return sim, shuf


def summarize(sim: np.ndarray, shuf: np.ndarray) -> dict[str, float]:
    """Mean similarities and the rescaled score (used per configuration and per bootstrap resample)."""
    sem, sem_shuf = float(np.mean(sim)), float(np.mean(shuf))
    return {"sem": sem, "sem_shuf": sem_shuf, "sem_resc": rescaled(sem, sem_shuf)}


def semantic_scores(
    hyp: Sequence[str], ref: Sequence[str], groups: Sequence, seed: int = 0, embed: Embedder | None = None
) -> dict[str, float]:
    """``sem``, ``sem_shuf`` and ``sem_resc`` of generated descriptions ``hyp`` against references ``ref``.

    ``groups`` gives the video of each pair (shuffled pairs never stay within a video). ``embed`` maps a
    list of texts to an (n, d) array; default: multilingual-E5 (``embed_e5``).
    """
    if len(hyp) != len(ref):
        raise ValueError(f"{len(hyp)} generated descriptions for {len(ref)} references")
    if len(hyp) == 0:
        raise ValueError("no descriptions to score")
    embed = embed or embed_e5
    emb = np.asarray(embed(list(hyp) + list(ref)))
    sim, shuf = pair_similarities(emb[: len(hyp)], emb[len(hyp) :], groups, seed)
    return summarize(sim, shuf)


@lru_cache(maxsize=1)
def _load_e5(device: str):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
    model = AutoModel.from_pretrained(TEXT_MODEL).to(device).eval()  # float32: deterministic enough to 0.001
    return tok, model


def embed_e5(texts: Sequence[str], device: str | None = None, batch: int = 64) -> np.ndarray:
    """L2-normalized mean-pooled multilingual-E5 embeddings, "query: " prefix (needs torch, transformers)."""
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = _load_e5(device)
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            chunk = [PREFIX + str(t) for t in texts[i : i + batch]]
            enc = tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            out.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.config.hidden_size))


# Second text encoder, for a robustness check only: does the ranking of the configurations depend on E5?
# The SigLIP 2 text tower is already in the team cache (scripts/embed_texts.py). It was trained for
# image-text matching, not for text similarity, so its absolute scores are not comparable with E5's:
# only the ranking and the sign of paired differences are meaningful.
SIGLIP_MODEL = "google/siglip2-so400m-patch16-256"
SIGLIP_MAX_TOKENS = 64


@lru_cache(maxsize=1)
def _load_siglip2(device: str):
    import torch
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(SIGLIP_MODEL)
    model = AutoModel.from_pretrained(SIGLIP_MODEL, dtype=torch.float32).to(device).eval()
    return processor, model


def embed_siglip2(texts: Sequence[str], device: str | None = None, batch: int = 64) -> np.ndarray:
    """L2-normalized SigLIP 2 text embeddings, encoded as in scripts/embed_texts.py (needs torch, transformers)."""
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = _load_siglip2(device)
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            chunk = [str(t) for t in texts[i : i + batch]]
            enc = processor(
                text=chunk, padding="max_length", max_length=SIGLIP_MAX_TOKENS, truncation=True, return_tensors="pt"
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            feats = model.get_text_features(**enc)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            out.append(torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy())
    if not out:
        return np.zeros((0, model.config.text_config.hidden_size), dtype=np.float32)
    return np.concatenate(out).astype(np.float32)


EMBEDDERS: dict[str, Embedder] = {"e5": embed_e5, "siglip2": embed_siglip2}


def get_embedder(name: str) -> Embedder:
    """The text embedder registered under ``name`` (``e5`` or ``siglip2``)."""
    if name not in EMBEDDERS:
        raise ValueError(f"unknown text model {name!r}; choose one of {sorted(EMBEDDERS)}")
    return EMBEDDERS[name]
