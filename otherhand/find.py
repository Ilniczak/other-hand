"""Step 1. Finds public two-armed datasets that have a camera on each wrist and joints for each arm.

    python -m otherhand.find
"""

import csv
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .hub import info, search

WORDS = ["aloha", "bimanual", "bi_so100", "bi_so101", "bi-so101", "dual", "trossen", "yam", "openarm", "agilex", "piper", "arx", "two_arm", "wrist", "fold", "handover", "towel", "koch"]
SIDE = {"left": re.compile(r"(^|[^a-z])(left|l)([^a-z]|$)"), "right": re.compile(r"(^|[^a-z])(right|r)([^a-z]|$)")}


def names_of(feature):
    names = feature.get("names")
    while isinstance(names, dict):
        names = next(iter(names.values()), None)
    if isinstance(names, list) and len(names) == 1 and isinstance(names[0], list):
        names = names[0]
    return [str(n).lower() for n in names] if isinstance(names, list) else []


def side_of(name):
    here = [s for s, rule in SIDE.items() if rule.search(name.lower())]
    return here[0] if len(here) == 1 else None


def cameras(features):
    """The two wrist cameras: {"left": key, "right": key}, or None. Cameras that only stand on the left or right do not count."""
    found = {"left": [], "right": []}
    for key, feature in features.items():
        if feature.get("dtype") == "video" and side_of(key.split(".")[-1]) and re.search("wrist|hand|gripper|arm", key.lower()):
            found[side_of(key.split(".")[-1])].append(key)
    if len(found["left"]) == len(found["right"]) == 1:
        return {s: k[0] for s, k in found.items()}
    return None


def arms(features):
    """Which columns of observation.state belong to which arm, from their names. Grippers do not count, because they do not move the camera."""
    state = features.get("observation.state")
    if not state:
        return None
    names = names_of(state)
    columns = {s: [i for i, n in enumerate(names) if side_of(n) == s and not re.search("grip|jaw|finger|vel|effort|torque|current", n)] for s in SIDE}
    if min(len(c) for c in columns.values()) >= 4:
        return columns
    return None


def check(dataset):
    try:
        about = info(dataset)
        eyes, joints = cameras(about["features"]), arms(about["features"])
        return dataset, about.get("codebase_version"), about.get("robot_type"), about.get("total_episodes"), about.get("fps"), eyes, joints
    except Exception as e:
        return dataset, type(e).__name__, None, None, None, None, None


if __name__ == "__main__":
    found = {}
    for word in WORDS:
        for name, downloads in search(word).items():
            found.setdefault(name, downloads)
    print(len(found), "datasets to look at", flush=True)
    with ThreadPoolExecutor(12) as pool:
        rows = [r for r in pool.map(check, found) if r[5] and r[6]]
    Path("results").mkdir(exist_ok=True)
    with open("results/candidates.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["dataset", "version", "robot", "episodes", "fps", "left_camera", "right_camera", "left_joints", "right_joints", "downloads"])
        for r in rows:
            out.writerow([*r[:5], r[5]["left"], r[5]["right"], " ".join(map(str, r[6]["left"])), " ".join(map(str, r[6]["right"])), found[r[0]]])
    print(len(rows), "have a camera on each wrist and named joints for each arm")
