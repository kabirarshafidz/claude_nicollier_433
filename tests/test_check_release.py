"""Acceptance tests for scripts/check_release.py (fabricated file names only, no network)."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_release import (  # noqa: E402
    DEFAULT_REPO,
    check_links,
    forbidden_files,
    large_files,
    main,
    missing_files,
    tree_url,
)

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def test_code_and_documents_are_allowed():
    paths = ["README.md", "scripts/train_boundaries.py", "slurm/reproduce.sbatch", "report/main.tex", "pyproject.toml"]
    assert forbidden_files(paths) == []


def test_data_extensions_are_forbidden_in_any_case():
    paths = ["a.py", "notes/scores.csv", "x/labels.XLSX", "emb.npy", "feats.npz", "model.pkl", "clip.mp4", "t.jsonl"]
    assert forbidden_files(paths) == [
        "notes/scores.csv",
        "x/labels.XLSX",
        "emb.npy",
        "feats.npz",
        "model.pkl",
        "clip.mp4",
        "t.jsonl",
    ]


def test_forbidden_folders_at_any_depth():
    paths = ["data/readme.txt", "outputs/describe/nn.json", "src/results/table.txt", "tasks/TASK.md", "src/data.py"]
    assert forbidden_files(paths) == [
        "data/readme.txt",
        "outputs/describe/nn.json",
        "src/results/table.txt",
        "tasks/TASK.md",
    ]


def test_images_only_in_report_figures():
    paths = ["report/figures/models.png", "report/figures/a.jpg", "report/frame.png", "figures/b.png"]
    assert forbidden_files(paths) == ["report/frame.png", "figures/b.png"]


def test_large_files_strictly_above_the_limit_sorted():
    sizes = {"b.py": 2_000_000, "a.py": 1_000_000, "c.tex": 1_000_001, "d.md": 10}
    assert large_files(sizes, max_bytes=1_000_000) == ["b.py", "c.tex"]
    assert large_files(sizes, max_bytes=5_000_000) == []


def test_missing_required_files():
    assert missing_files(["README.md", "requirements.txt", "a.py"]) == []
    assert missing_files(["a.py", "requirements.txt"]) == ["README.md"]
    assert missing_files([]) == ["README.md", "requirements.txt"]


def test_tree_url():
    assert tree_url("owner/repo", COMMIT) == f"https://github.com/owner/repo/tree/{COMMIT}"
    assert DEFAULT_REPO == "kabirarshafidz/claude_nicollier_433"
    for bad_commit in ("0123456", COMMIT.upper(), COMMIT + "0"):
        with pytest.raises(ValueError):
            tree_url("owner/repo", bad_commit)
    with pytest.raises(ValueError):
        tree_url("https://github.com/owner/repo", COMMIT)


def test_check_links_uses_the_given_fetch_in_order():
    seen = []

    def fetch(url):
        seen.append(url)
        return 200 if url.endswith("/repo") else 404

    out = check_links("owner/repo", COMMIT, fetch)
    assert list(out) == ["https://github.com/owner/repo", f"https://github.com/owner/repo/tree/{COMMIT}"]
    assert list(out.values()) == [200, 404]
    assert seen == list(out)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A fabricated git repository with the required files staged (no commit needed)."""
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    for name in ("README.md", "requirements.txt", "a.py"):
        Path(name).write_text("x\n")
    subprocess.run(["git", "add", "."], check=True)
    return tmp_path


def test_main_all_checks_pass(repo, capsys):
    assert main(["--repo", "owner/repo", "--commit", COMMIT], fetch=lambda url: 200) == 0
    out = capsys.readouterr().out
    assert "all checks passed" in out
    assert "[FAIL]" not in out


def test_main_fails_on_a_tracked_data_file(repo, capsys):
    Path("scores.csv").write_text("1\n")
    subprocess.run(["git", "add", "-f", "scores.csv"], check=True)
    assert main(["--repo", "owner/repo", "--commit", COMMIT], fetch=lambda url: 200) == 1
    assert "scores.csv" in capsys.readouterr().out


def test_main_fails_when_the_link_is_not_public(repo, capsys):
    assert main(["--repo", "owner/repo", "--commit", COMMIT], fetch=lambda url: 404) == 1
    assert "2 checks failed" in capsys.readouterr().out


def test_main_offline_skips_the_network(repo):
    def fetch(url):
        raise AssertionError("no network call expected")

    assert main(["--repo", "owner/repo", "--commit", COMMIT, "--offline"], fetch=fetch) == 0
