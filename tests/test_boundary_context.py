import numpy as np
import pandas as pd

from nicollier.boundary_context import context_table, video_context


def test_video_context_neighbours():
    times = np.array([10.0, 0.0, 3.0, 100.0])
    scores = np.array([0.2, 0.9, 0.5, 0.4])
    f = video_context(times, scores)
    # candidate at 3 s: the stronger one at 0 s is inside the 5 s window
    assert f["ctx_max_5s"][2] == 0.9 and f["ctx_rank_5s"][2] == 1
    assert np.isclose(f["ctx_margin_5s"][2], -0.4)
    # candidate at 100 s is alone within 60 s
    assert f["ctx_max_60s"][3] == 0.0 and f["ctx_rank_60s"][3] == 0
    # best candidate has no higher neighbour
    assert np.isclose(f["ctx_log_dist_higher"][1], np.log1p(600.0))
    assert np.isclose(f["ctx_log_dist_higher"][0], np.log1p(7.0))


def test_context_table_per_video():
    table = pd.DataFrame({"file_id": ["a", "a", "b"], "time": [0.0, 2.0, 1.0]})
    ctx = context_table(table, np.array([0.1, 0.8, 0.5]))
    assert ctx.loc[0, "ctx_max_5s"] == 0.8 and ctx.loc[2, "ctx_max_5s"] == 0.0
    sub = context_table(table, np.array([0.1, 0.8, 0.5]), rows=np.array([2]))
    assert list(sub.index) == [2]
