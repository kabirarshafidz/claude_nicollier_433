import numpy as np
import pandas as pd

from nicollier.category_model import HierarchicalCategoryModel


def _toy(rng, tapes):
    rows, emb = [], []
    for f, cat in tapes:
        for k in range(6):
            cut = k % 3 == 0
            rows.append(
                {
                    "file_id": f,
                    "row": len(rows),
                    "category": "Plan de coupe" if cut else cat,
                    "start": 0.0,
                    "end": 1.0,
                    "duration_log": 1.0,
                    "zs_A": 0.0,
                    "sim_to_video": 0.0,
                    "dark_frac": float(cut) + rng.normal(0, 0.05),
                    "video_speech_frac": (1.0 if cat == "A" else 0.0) + rng.normal(0, 0.05),
                }
            )
            emb.append(rng.normal(size=4))
    t = pd.DataFrame(rows)
    e = np.array(emb, dtype=np.float32)
    return t, e, np.zeros_like(e), np.zeros((len(t), 3), np.float32)


def test_hierarchical_model_learns_cutaways_and_tape_category():
    rng = np.random.default_rng(0)
    tapes = [(f"t{i}", "A" if i % 2 else "B") for i in range(10)]
    t, e, ve, tve = _toy(rng, tapes)
    model = HierarchicalCategoryModel(tape_embeddings=False).fit(t, e, ve, tve, ["A", "B", "Plan de coupe"])
    t2, e2, ve2, tve2 = _toy(rng, [("n1", "A"), ("n2", "B")])
    pred = model.predict(t2, e2, ve2, tve2)
    assert (pred == t2["category"].to_numpy()).mean() > 0.9


def test_vlm_tape_columns_only_used_by_c10():
    from nicollier.category_model import split_columns

    t = pd.DataFrame(
        {
            "file_id": ["a"],
            "category": ["A"],
            "zs_A": [0.1],
            "dark_frac": [0.0],
            "video_speech_frac": [0.5],
            "video_vlm_A": [0.9],
            "sim_to_video": [0.0],
        }
    )
    default = split_columns(t, ["A"])
    with_vlm = split_columns(t, ["A"], vlm=True)
    assert "video_vlm_A" not in default["video"] + default["tape"]
    assert "video_vlm_A" in with_vlm["video"] and "video_vlm_A" in with_vlm["tape"]
    assert "video_speech_frac" in default["tape"]
