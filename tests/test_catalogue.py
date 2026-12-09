import pandas as pd

from nicollier.catalogue import catalogue_table, segment_key
from nicollier.timecode import parse_timecode


def test_catalogue_format():
    pred = pd.DataFrame(
        {
            "file_id": ["10", "10", "2"],
            "start": [0.0, 60.0, 0.0],
            "end": [60.0, 120.0, 30.0],
            "pred": ["Plan de coupe", "Programme", "Programme"],
        }
    )
    table = catalogue_table(pred, {"10": 30000 / 1001, "2": 25.0}, {segment_key("10", 2): {"en": "E", "fr": "F"}})
    assert list(table["fichier"]) == [2, 10, 10]
    assert list(table["ordre"]) == [1, 1, 2]
    assert ";" in table.loc[1, "tc in"] and ":" in table.loc[0, "tc out"]
    assert table.loc[0, "tc out"] == "00:00:29:24"
    assert table.loc[2, "commentaire en"] == "E" and table.loc[1, "commentaire en"] == ""
    assert parse_timecode(table.loc[2, "tc in"]).to_seconds(30000 / 1001) > 59.9
