"""Acceptance tests for the second text encoder of nicollier.semantic (no model is loaded)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from nicollier.semantic import EMBEDDERS, SIGLIP_MODEL, embed_e5, embed_siglip2, get_embedder

SRC = Path(__file__).resolve().parents[1] / "src"


def test_embedders_by_name():
    assert sorted(EMBEDDERS) == ["e5", "siglip2"]
    assert get_embedder("e5") is embed_e5
    assert get_embedder("siglip2") is embed_siglip2


def test_unknown_text_model_raises():
    with pytest.raises(ValueError):
        get_embedder("bert")


def test_siglip_model_is_the_one_already_cached():
    assert SIGLIP_MODEL == "google/siglip2-so400m-patch16-256"


def test_import_stays_lazy():
    code = "import sys, nicollier.semantic; print(int('torch' in sys.modules or 'transformers' in sys.modules))"
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == "0"
