import numpy as np
from test_pairing import film

from otherhand import one_arm, pairing


def films(*names):
    return {f"observation.images.{n}": {"dtype": "video"} for n in names}


def test_names_say_which_camera_should_be_on_the_wrist():
    assert one_arm.roles(films("wrist", "top", "laptop")) == {"wrist": "observation.images.wrist", "stands": ["observation.images.top", "observation.images.laptop"]}
    assert one_arm.roles(films("phone", "main")) is None  # the names say nothing
    assert one_arm.roles(films("wrist_front", "top")) is None  # a name that says both


def test_busy_moments_are_spread_and_busy():
    speed = np.tile(np.repeat([0.0, 0.02], 60), 15)  # rests for two seconds, moves for two, a minute long
    moments = one_arm.busy_moments([(0, np.cumsum(speed)[:, None], None)], [0], 30)
    assert len(moments) == one_arm.MOMENTS
    assert all(2 <= (second + pairing.STEP / 2) % 4 <= 4 for _, second in moments)
    assert moments[-1][1] - moments[0][1] > 40


def test_finds_the_camera_on_the_wrist_whatever_it_is_called(tmp_path):
    film(tmp_path / "moves.mp4", 40 + 40 * np.sin(np.arange(600) / 9))
    film(tmp_path / "stands.mp4", np.zeros(600), passing=True)
    seconds = [1.0, 3.0, 5.0, 7.0, 9.0]
    moves, stands = (pairing.changes(str(tmp_path / f"{n}.mp4"), seconds) for n in ("moves", "stands"))
    names = {"wrist": "wrist", "stands": ["top"]}
    assert one_arm.verdict({"wrist": moves, "top": stands}, names)["verdict"] == "the name fits"
    wrong = one_arm.verdict({"wrist": stands, "top": moves}, names)
    assert wrong["verdict"] == "another camera is on the wrist" and wrong["on_the_arm"] == "top"
    assert one_arm.verdict({"wrist": stands, "top": stands}, names)["verdict"] == "cannot tell"


def test_no_answer_when_both_pictures_move():
    seen = {"wrist": [[6.0] * 48] * 8, "top": [[18.0] * 48] * 8}  # a head of lettuce in the hand covers most of the picture
    assert one_arm.verdict(seen, {"wrist": "wrist", "stands": ["top"]})["verdict"] == "cannot tell"


def test_the_fix_gives_each_camera_the_name_of_the_other():
    assert pairing.fix("a", "b") == """--rename_map='{"a": "b", "b": "a"}'"""
