"""Tests on a small fabricated index (no archive data)."""

import numpy as np
import pytest

from nicollier.labels import (
    build_reference,
    group_by_file,
    guess_fps,
    load_segments,
    normalize_header,
    read_label_table,
    segments_to_seconds,
)

HEADER = "ordre,fichier,tc in,tc out,intitulé event,commentaire fr,commentaire en\n"
ROWS = [
    '1,7,00:00:02:00,00:00:09:24,Plan de coupe,Générique. "TITLE A",Generic. "TITLE A"',
    '2,7,00:00:10:00,00:01:00:00,Entraînement,"Ligne 1\nligne 2, avec virgule",Training',
    # gap of ~2 minutes, not indexed
    "3,7,00:03:00:00,00:03:30:00,Programme,Interview,Interview",
    "1,8,00;00;00;00,00;00;05;00,Plan de coupe,Mire,Test pattern",
    "2,8,00;00;05;01,00;00;20;00,Programme,x,x",
    "3,8,bad,00;00;30;00,Programme,x,x",
    ",,,,,,",
]


@pytest.fixture
def index_csv(tmp_path):
    path = tmp_path / "index.csv"
    path.write_text(HEADER + "\n".join(ROWS) + "\n", encoding="utf-8")
    return path


def test_normalize_header():
    assert normalize_header("intitulé event") == "intitule_event"
    assert normalize_header(" TC  in ") == "tc_in"


def test_read_table_handles_multiline_cells(index_csv):
    table = read_label_table(index_csv)
    assert list(table.columns[:3]) == ["row", "order", "file_id"]
    assert len(table) == 6  # empty row dropped
    assert "virgule" in table.loc[1, "desc_fr"]


def test_semicolon_delimited_file(tmp_path):
    path = tmp_path / "index.csv"
    text = HEADER.replace(",", ";") + "1;7;00:00:02:00;00:00:09:24;Plan de coupe;a;b\n"
    path.write_text(text, encoding="cp1252")
    assert read_label_table(path).loc[0, "category"] == "Plan de coupe"


def test_load_segments_reports_bad_rows(index_csv):
    segments, issues = load_segments(index_csv)
    assert len(segments) == 5
    assert len(issues) == 1 and issues[0].row == 7


def test_guess_fps(index_csv):
    groups = group_by_file(load_segments(index_csv)[0])
    assert guess_fps(groups["7"]) == 25.0
    assert guess_fps(groups["8"]) == pytest.approx(29.97, abs=0.01)


def test_reference_required_optional_ignore(index_csv):
    groups = group_by_file(load_segments(index_csv)[0])
    spans = segments_to_seconds(groups["7"], 25.0)
    assert spans.loc[0, "end"] == pytest.approx(10.0)  # tc out is inclusive
    ref = build_reference(spans, contiguity_tol=1.0)
    np.testing.assert_allclose(ref.required, [10.0])
    np.testing.assert_allclose(ref.optional, [2.0, 60.04, 180.0, 210.04])
    assert ref.ignore[0] == (0.0, 2.0)
    assert ref.ignore[1] == pytest.approx((60.04, 180.0))


def test_reference_known_duration_drops_trivial_end(index_csv):
    groups = group_by_file(load_segments(index_csv)[0])
    spans = segments_to_seconds(groups["8"], 30000 / 1001)
    ref = build_reference(spans, duration=20.05)
    assert len(ref.required) == 1 and len(ref.optional) == 0 and ref.ignore == []


def test_label_timebase(tmp_path):
    from nicollier.labels import label_timebase

    path = tmp_path / "index.csv"
    path.write_text(
        HEADER
        + "1,1,00:00:01:00,00:00:02:27,Programme,x,x\n"  # frame 27: 30 fps timebase
        + "1,2,00:00:01:00,00:00:02:20,Programme,x,x\n"
        + "1,3,00;00;01;00,00;00;02;20,Programme,x,x\n",
        encoding="utf-8",
    )
    groups = group_by_file(load_segments(path)[0])
    assert label_timebase(groups["1"], 25.0) == 30.0
    assert label_timebase(groups["2"], 25.0) == 25.0
    assert label_timebase(groups["3"], 30000 / 1001) == pytest.approx(29.97, abs=0.01)
    spans = segments_to_seconds(groups["1"], 25.0)
    assert spans.loc[0, "end"] == pytest.approx(2 + 28 / 30)
