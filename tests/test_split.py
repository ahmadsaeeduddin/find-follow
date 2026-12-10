"""Cutting tracklets at long holes (journal E007), on the shape of vtest #27."""

import pandas as pd

from traceid.tracking.split import split_at_gaps


def _track(tid, frames):
    return pd.DataFrame({"frame": frames, "time_s": [f / 10 for f in frames], "track_id": tid,
                         "x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 30.0, "score": 0.9})


def _vtest_27():
    # #27 on vtest: short holes at 166->168 and 317->320, a 1.7 s hole at 343->360
    frames27 = ([f for f in range(158, 344) if f not in (167, 318, 319)]
                + list(range(360, 404)))
    return pd.concat([_track(27, frames27), _track(42, list(range(357, 522)))])


def test_cuts_only_the_long_hole():
    out, cuts = split_at_gaps(_vtest_27(), max_gap_frames=10)  # 1 s at 10 fps
    assert cuts == [{"track_id": 27, "new_id": 43, "last_frame": 343, "next_frame": 360}]
    by_id = {t: sorted(g.frame) for t, g in out.groupby("track_id")}
    assert set(by_id) == {27, 42, 43}
    assert by_id[27][0] == 158 and by_id[27][-1] == 343   # short holes left alone
    assert by_id[43] == list(range(360, 404))
    assert by_id[42] == list(range(357, 522))              # other tracks untouched
    assert len(out) == len(_vtest_27())                     # no row lost or added


def test_several_holes_get_new_ids_in_order():
    t = _track(5, [0, 1, 2, 20, 21, 40, 41])
    out, cuts = split_at_gaps(t, max_gap_frames=5)
    assert [c["new_id"] for c in cuts] == [6, 7]
    assert [(c["last_frame"], c["next_frame"]) for c in cuts] == [(2, 20), (21, 40)]
    assert sorted(out.track_id.unique()) == [5, 6, 7]


def test_off_or_no_hole_changes_nothing():
    t = _vtest_27()
    for gap in (0, 20):
        out, cuts = split_at_gaps(t, max_gap_frames=gap)
        assert cuts == []
        assert sorted(out.track_id.unique()) == [27, 42]
