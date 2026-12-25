"""Step 2. Which arm carries which camera? Compares movement in the picture with movement of the joints.

A camera on a wrist sees everything move when its own arm moves, and very little when only the other arm moves. So the
joints say where to look: moments when one arm moves and the other one rests. Only those split seconds of video are read.

    python -m otherhand.pairing lerobot/aloha_static_cups_open
"""

import argparse
import json
import urllib.request

import av
import numpy as np

from .find import arms, cameras
from .hub import base, info, opener, parquet

STEP = 0.4  # seconds between the two pictures that are compared
MOVES = 0.35  # share of the arm's own fast speed (90th percentile of the moments when it moves at all)
RESTS = 0.3  # the other arm does at most this share of it
MOMENTS = 10  # for each arm
FEW = 4  # fewer than this for one arm: no answer
NOISE = 0.5  # grey levels, so that two still pictures do not give a wild ratio
STILL_CAMERA = 1.5  # grey levels: a camera on a moving arm changes far more
CLEAR = 1.5  # how much more a camera must change for a clear answer
SMALL, BLOCK = (80, 60), 10  # pictures are made small and cut into 8 x 6 squares
STILL = 30  # percentile of the squares


def tables(url, about, eyes=None, episodes=4):
    """[(episode, states, {camera: (file, start second)})] of a few episodes."""
    eyes = eyes or cameras(about["features"])
    if about["codebase_version"].startswith("v3"):
        meta = parquet(f"{url}meta/episodes/chunk-000/file-000.parquet").to_pandas()
        same = np.all([(meta[f"videos/{key}/{part}"] == meta[f"videos/{key}/{part}"].iloc[0]) for key in eyes.values() for part in ("chunk_index", "file_index")], axis=0)
        same &= (meta["data/file_index"] == meta["data/file_index"].iloc[0]).to_numpy()  # all in one file: one table and two videos to open
        meta = meta[same]
        chosen = meta.iloc[np.unique(np.linspace(0, len(meta) - 1, min(len(meta), 3 * episodes)).astype(int))]
        name = about["data_path"].format(chunk_index=chosen.iloc[0]["data/chunk_index"], file_index=chosen.iloc[0]["data/file_index"])
        table = parquet(url + name, ["observation.state", "episode_index"])
        number, state = table["episode_index"].to_numpy(), table["observation.state"].to_numpy(zero_copy_only=False)
        return [(int(row.episode_index), np.stack(state[number == row.episode_index]),
                 {side: (about["video_path"].format(video_key=key, chunk_index=row[f"videos/{key}/chunk_index"], file_index=row[f"videos/{key}/file_index"]),
                         float(row[f"videos/{key}/from_timestamp"])) for side, key in eyes.items()}) for _, row in chosen.iterrows()]
    out = []
    for e in np.unique(np.linspace(0, about["total_episodes"] - 1, episodes + 2).astype(int)[1:-1]):
        place = dict(episode_chunk=int(e) // about.get("chunks_size", 1000), episode_index=int(e))
        state = np.stack(parquet(url + about["data_path"].format(**place), ["observation.state"])["observation.state"].to_numpy(zero_copy_only=False))
        out.append((int(e), state, {side: (about["video_path"].format(video_key=key, **place), 0.0) for side, key in eyes.items()}))
    return out


def telling_moments(episodes, joints, fps):
    """{"left": [(episode, second)], "right": ...}: this arm moves, the other one rests, for STEP seconds."""
    step, moved = max(1, round(STEP * fps)), {}
    for side in joints:
        moved[side] = []
        for _, state, _ in episodes:
            part = np.abs(np.diff(state[:, joints[side]].astype(np.float64), axis=0)).sum(1)
            path = np.r_[0, np.cumsum(part)]
            moved[side].append(path[step:] - path[:-step] if len(path) > step else np.zeros(0))
    fast = {}
    for side in joints:
        everything = np.concatenate(moved[side])
        busy = everything[everything > 0.05 * everything.max()] if everything.size and everything.max() > 0 else everything
        fast[side] = np.percentile(busy, 90) if busy.size else 0.0
    if min(fast.values()) <= 0:
        return {"left": [], "right": []}
    out = {}
    for side, other in (("left", "right"), ("right", "left")):
        places = []
        for i in range(len(episodes)):
            mine, theirs = moved[side][i] / fast[side], moved[other][i] / fast[other]
            good, last = np.flatnonzero((mine > MOVES) & (theirs < RESTS * mine)), -(10**9)
            for k in good:
                if k - last >= 2 * step:
                    places.append((theirs[k] / mine[k], i, k / fps))
                    last = k
        places = sorted(places)[:MOMENTS]  # the clearest ones
        out[side] = [(i, second) for _, i, second in places]
    return out


def direct(url):
    """The address behind the redirect, so that jumping in the video does not count as new requests to the Hub."""
    if not url.startswith("http"):
        return url
    with opener.open(urllib.request.Request(url, method="HEAD"), timeout=60) as reply:
        return reply.url


def changes(url, seconds):
    """How much every square of the picture changes in STEP seconds, at each of these times."""
    out = []
    with av.open(direct(url), timeout=60) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 1
        for second in seconds:
            video.seek(int(second / stream.time_base), stream=stream)
            pair = []
            for frame in video.decode(stream):
                if frame.time >= second + len(pair) * STEP - 1e-3:
                    pair.append(frame.reformat(width=SMALL[0], height=SMALL[1], format="gray").to_ndarray().astype(np.float32))
                    if len(pair) == 2:
                        break
            if len(pair) < 2:
                out.append(None)
                continue
            change = pair[1] - pair[0]
            change = np.abs(change - np.median(change))  # a lamp or the automatic exposure changes every pixel at once
            out.append(change.reshape(SMALL[1] // BLOCK, BLOCK, SMALL[0] // BLOCK, BLOCK).mean((1, 3)).ravel().round(1).tolist())
    return out


def moved(squares):
    """When a camera moves, everything in its picture changes. When something moves in front of it, some squares stay the same."""
    return float(np.percentile(squares, STILL))


def look(dataset, about=None):
    """[(which arm moves, episode, second, squares of the left camera, squares of the right camera)]"""
    about = about or info(dataset)
    url, joints = base(dataset), arms(about["features"])
    episodes = tables(url, about)
    moments = telling_moments(episodes, joints, about["fps"])
    if min(len(m) for m in moments.values()) < FEW:
        return []
    rows = [(side, i, second) for side in moments for i, second in moments[side]]
    seen = {}
    for eye in ("left", "right"):
        files = {}
        for n, (_, i, second) in enumerate(rows):
            name, start = episodes[i][2][eye]
            files.setdefault(name, []).append((start + second, n))
        for name, wanted in files.items():
            wanted.sort()
            for (_, n), change in zip(wanted, changes(url + name, [w[0] for w in wanted])):
                seen[eye, n] = change
    return [(side, episodes[i][0], round(second, 2), seen["left", n], seen["right", n]) for n, (side, i, second) in enumerate(rows)]


def verdict(rows):
    """Which arm does each camera follow, and what does that say about the dataset?

    "left" and "right" say how many times more a camera changes when the arm it is named after moves than when the other arm does.
    """
    good = [(*r[:3], moved(r[3]), moved(r[4])) for r in rows if r[3] and r[4]]
    count = {side: sum(r[0] == side for r in good) for side in ("left", "right")}
    result = dict(moments=min(count.values()), left=np.nan, right=np.nan, agree=np.nan, left_follows="", right_follows="", verdict="cannot tell")
    if result["moments"] < FEW:
        return result
    for eye, side, other in ((3, "left", "right"), (4, "right", "left")):
        own, across = (float(np.median([r[eye] for r in good if r[0] == s])) for s in (side, other))
        result[side] = (own + NOISE) / (across + NOISE)
        follows = side if result[side] > CLEAR else other if result[side] < 1 / CLEAR else "unclear"
        result[f"{side}_follows"] = "no arm" if follows == "unclear" and max(own, across) < STILL_CAMERA else follows
    # in how many moments does the camera of the moving arm change more, after evening out the two cameras
    even = [float(np.median([r[eye] for r in good])) + NOISE for eye in (3, 4)]
    result["agree"] = float(np.mean([(r[3] / even[0] > r[4] / even[1]) == (r[0] == "left") for r in good]))
    pair = (result["left_follows"], result["right_follows"])
    if pair == ("left", "right"):
        result["verdict"] = "right way round"
    elif pair == ("right", "left"):
        result["verdict"] = "swapped"
    elif "no arm" in pair:
        result["verdict"] = "a camera that follows no arm"
    return result


def fix(a, b):
    """The option of lerobot-train that gives two cameras each other's name, without touching the dataset."""
    return f"--rename_map='{json.dumps({a: b, b: a})}'"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    a = p.parse_args()
    r = verdict(look(a.dataset))
    print(f"{r['verdict'].upper()}  ({r['moments']} telling moments for each arm)")
    if r["moments"] >= FEW:
        for side, other in (("left", "right"), ("right", "left")):
            more, less = (side, other) if r[side] >= 1 else (other, side)
            print(f'the camera called "{side}" changes {max(r[side], 1 / r[side]):.1f} times more when the {more} arm moves than when the {less} one does')
    if r["verdict"] == "swapped":
        print("if the cameras have the wrong names and not the joints, fine-tune with", fix(*cameras(info(a.dataset)["features"]).values()))
