import av
import numpy as np
import pytest

from otherhand import find, pairing

JOINTS = {"left": [0, 1], "right": [2, 3]}


def taking_turns(n=600, fps=30, wobble=0.0):
    """The left arm moves for two seconds, then the right one, and so on."""
    rng = np.random.default_rng(0)
    speed = np.zeros((n, 4))
    for t in range(n):
        speed[t, :2] = 0.02 if (t // 60) % 2 == 0 else wobble
        speed[t, 2:] = 0.02 if (t // 60) % 2 == 1 else wobble
    return np.cumsum(speed * rng.choice([-1, 1], (1, 4)), 0)


def film(path, camera, n=600, fps=30, passing=False):
    """A picture of a textured table that slides when the camera moves. `passing`: a block crosses the view instead."""
    rng = np.random.default_rng(1)
    table = np.kron(rng.integers(40, 215, (40, 60)), np.ones((8, 8))).astype(np.uint8)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 160, 120, "yuv420p"
        stream.bit_rate = 4_000_000
        for t in range(n):
            x = int(camera[t])
            picture = table[60:180, 40 + x : 200 + x].copy()
            if passing:
                picture[80:120, (2 * t) % 120 : (2 * t) % 120 + 40] = 255
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.stack([picture] * 3, -1), format="rgb24").reformat(format="yuv420p")))
        out.mux(stream.encode())


def rows(folder, state, eyes):
    moments = pairing.telling_moments([(0, state, None)], JOINTS, 30)
    order = [(side, second) for side in moments for _, second in moments[side]]
    seen = {eye: pairing.changes(str(folder / f"{eye}.mp4"), [s for _, s in order]) for eye in eyes}
    return [(side, 0, second, seen["left"][n], seen["right"][n]) for n, (side, second) in enumerate(order)]


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    folder, state = tmp_path_factory.mktemp("films"), taking_turns()
    slide = lambda side: 40 + 40 * np.sin(6 * state[:, JOINTS[side][0]])
    film(folder / "left.mp4", slide("left"))
    film(folder / "right.mp4", slide("right"))
    film(folder / "fixed.mp4", np.zeros(600), passing=True)
    return folder, state


def swap(rows):
    return [(side, e, s, right, left) for side, e, s, left, right in rows]


def test_right_way_round_and_swapped(studio):
    found = rows(*studio, ("left", "right"))
    assert pairing.verdict(found)["verdict"] == "right way round"
    assert pairing.verdict(swap(found))["verdict"] == "swapped"


def test_a_fixed_camera_is_not_taken_for_a_wrist_camera(studio):
    folder, state = studio
    good = rows(folder, state, ("left", "right"))
    fixed = pairing.changes(str(folder / "fixed.mp4"), [r[2] for r in good])
    result = pairing.verdict([(*r[:4], f) for r, f in zip(good, fixed)])
    assert result["verdict"] == "a camera that follows no arm" and result["right_follows"] == "no arm" and result["left_follows"] == "left"


def test_no_answer_when_the_arms_always_move_together():
    state = np.cumsum(np.full((600, 4), 0.02), 0)
    moments = pairing.telling_moments([(0, state, None)], JOINTS, 30)
    assert moments == {"left": [], "right": []}
    assert pairing.verdict([])["verdict"] == "cannot tell"


def test_telling_moments_are_the_right_ones():
    moments = pairing.telling_moments([(0, taking_turns(), None)], JOINTS, 30)
    assert len(moments["left"]) >= pairing.FEW and len(moments["right"]) >= pairing.FEW
    assert all(int(s * 30) // 60 % 2 == 0 for _, s in moments["left"]) and all(int(s * 30) // 60 % 2 == 1 for _, s in moments["right"])


def test_names_of_cameras_and_joints():
    features = {
        "observation.images.cam_high": {"dtype": "video"},
        "observation.images.cam_left_wrist": {"dtype": "video"},
        "observation.images.cam_right_wrist": {"dtype": "video"},
        "observation.state": {"names": [f"{s}_{j}.pos" for s in ("left", "right") for j in ("waist", "shoulder", "elbow", "wrist_roll", "gripper")]},
    }
    assert find.cameras(features) == {"left": "observation.images.cam_left_wrist", "right": "observation.images.cam_right_wrist"}
    assert find.arms(features) == {"left": [0, 1, 2, 3], "right": [5, 6, 7, 8]}
