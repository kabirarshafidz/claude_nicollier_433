import pytest

from nicollier.timecode import frames_to_timecode, parse_timecode, seconds_to_timecode

NTSC = 30000 / 1001


def test_parse_non_drop_and_drop():
    tc = parse_timecode("00:07:51:08")
    assert (tc.hours, tc.minutes, tc.seconds, tc.frames, tc.drop_frame) == (0, 7, 51, 8, False)
    assert parse_timecode("00;00;45;12").drop_frame
    assert str(parse_timecode(" 01;02;03;04 ")) == "01;02;03;04"


@pytest.mark.parametrize("bad", ["", "12:00", "00:61:00:00", "aa:bb:cc:dd", "00:00:00"])
def test_parse_rejects_garbage(bad):
    with pytest.raises(ValueError):
        parse_timecode(bad)


def test_pal_seconds():
    assert parse_timecode("00:01:00:00").to_seconds(25) == pytest.approx(60.0)
    assert parse_timecode("00:00:01:12").to_seconds(25) == pytest.approx(1.48)


def test_frame_field_must_fit_fps():
    with pytest.raises(ValueError):
        parse_timecode("00:00:01:27").to_seconds(25)


def test_drop_frame_skips_labels():
    # In drop-frame, 00;01;00;02 is the frame right after 00;00;59;29.
    a = parse_timecode("00;00;59;29").frame_index(30)
    b = parse_timecode("00;01;00;02").frame_index(30)
    assert b == a + 1
    # Every 10th minute keeps its labels.
    assert parse_timecode("00;10;00;00").frame_index(30) == 17982


def test_drop_frame_tracks_real_time():
    # One hour of drop-frame timecode is one hour of real time (within a frame).
    assert parse_timecode("01;00;00;00").to_seconds(NTSC) == pytest.approx(3600.0, abs=1 / NTSC)


@pytest.mark.parametrize("fps,drop", [(25, False), (NTSC, False), (NTSC, True), (60000 / 1001, True)])
def test_round_trip(fps, drop):
    for index in list(range(0, 5000, 7)) + [17981, 17982, 17983, 107892, 123456]:
        tc = frames_to_timecode(index, fps, drop)
        assert tc.frame_index(round(fps)) == index


def test_seconds_to_timecode():
    assert str(seconds_to_timecode(60.0, 25)) == "00:01:00:00"
