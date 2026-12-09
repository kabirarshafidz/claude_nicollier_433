"""SigLIP 2 text embeddings of (1) the category prompts and (2) the
archivists' descriptions of every indexed segment (queries for the retrieval
evaluation). Runs on SCITAS; writes ``<out>/text/siglip_texts.npz``.

Usage:
    python scripts/embed_texts.py --labels data/Indexation_selection.csv --out outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

from nicollier.labels import read_label_table
from nicollier.prompts import all_prompts

MODEL = "google/siglip2-so400m-patch16-256"


@torch.inference_mode()
def embed(model, processor, texts: list[str], device: str, batch: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        enc = processor(
            text=texts[i : i + batch], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        feats = model.get_text_features(**enc)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        out.append(torch.nn.functional.normalize(feats.float(), dim=-1).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL)
    model = (
        AutoModel.from_pretrained(MODEL, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    )

    prompts = all_prompts()
    table = read_label_table(args.labels)
    result = {
        "prompt_category": np.array([c for c, _ in prompts]),
        "prompt_emb": embed(model, processor, [t for _, t in prompts], device),
        "desc_row": table["row"].to_numpy(),
        "desc_en_emb": embed(model, processor, table["desc_en"].tolist(), device),
        "desc_fr_emb": embed(model, processor, table["desc_fr"].tolist(), device),
        "logit_scale": np.array(float(model.logit_scale.exp())),
        "logit_bias": np.array(float(model.logit_bias)),
    }
    (args.out / "text").mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "text" / "siglip_texts.npz", **result)
    print(f"prompts: {len(prompts)}   descriptions: {len(table)}   dim: {result['prompt_emb'].shape[1]}")


if __name__ == "__main__":
    main()
