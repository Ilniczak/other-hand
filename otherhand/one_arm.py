"""The same question for robots with one arm: is the camera called "wrist" really the one on the wrist?

When the arm moves, a camera on the arm sees everything move. A camera on a stand sees the arm move, and the rest of its picture stays.

    python -m otherhand.one_arm nikodembartnik/so101_pencil_holder_2
    python -m otherhand.one_arm --find        # public datasets, at most one of each person -> results/one_arm_candidates.csv
    python -m otherhand.one_arm --survey      # -> results/one_arm.csv
    python -m otherhand.one_arm --smolvla     # the published part of the data behind SmolVLA -> results/smolvla.csv
"""

import argparse
import json
import re
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .find import names_of
from .hub import CACHE, base, folders, info, search
from .pairing import CLEAR, NOISE, STEP, changes, fix, moved, tables

WORDS = ["so100", "so101", "so-100", "so-101", "lerobot_test", "record-test", "koch", "pick"]
WRIST = re.compile("wrist|gripper|hand")
STANDS = re.compile("top|front|side|over|above|table|high|third|scene|external|desk|bird|env")
NOT_THIS = re.compile("mobile|lekiwi|sim|mujoco|isaac|aloha|bi_|bimanual|dual|two_arm|eval")  # driving robots, simulations, two arms, robot's own runs
SMOLVLA = "HuggingFaceVLA/community_dataset_v1"  # its authors renamed the cameras by hand: image is the view from the top, image2 the wrist
MOMENTS, ENOUGH = 8, 4
ON_THE_ARM = 3  # grey levels: less than this can also be an arm that fills the picture of a camera on a stand


def roles(features):
    """{"wrist": key, "stands": [keys]} according to the names, or None if the names do not say it."""
    films = [k for k, f in features.items() if f.get("dtype") == "video"]
    last = {k: k.split(".")[-1].lower() for k in films}
    wrist = [k for k in films if WRIST.search(last[k]) and not STANDS.search(last[k])]
    stands = [k for k in films if STANDS.search(last[k]) and not WRIST.search(last[k])]
    return dict(wrist=wrist[0], stands=stands) if len(wrist) == 1 and stands else None


def busy_moments(episodes, columns, fps):
    """[(episode, second)] when the arm moves a lot for STEP seconds, spread over the recordings."""
    step, places = max(1, round(STEP * fps)), []
    for i, (_, state, _) in enumerate(episodes):
        path = np.r_[0, np.cumsum(np.abs(np.diff(state[:, columns].astype(np.float64), axis=0)).sum(1))]
        if len(path) > step:
            went = path[step:] - path[:-step]
            places += [(went[k], i, k / fps) for k in range(0, len(went), 2 * step)]
    if not places or max(p[0] for p in places) <= 0:
        return []
    strong = sorted(sorted(places, reverse=True)[: max(MOMENTS, len(places) // 4)], key=lambda p: p[1:])  # the fastest quarter
    return [strong[k][1:] for k in np.unique(np.linspace(0, len(strong) - 1, MOMENTS).astype(int))]


def look(dataset):
    """{camera: [squares of the picture, one list for every moment]}"""
    about = info(dataset)
    features, url = about["features"], base(dataset)
    eyes = {k: k for k, f in features.items() if f.get("dtype") == "video"}
    names = names_of(features["observation.state"])
    columns = [i for i, n in enumerate(names) if not re.search("grip|jaw|finger", n)] or list(range(features["observation.state"]["shape"][0]))
    episodes = tables(url, about, eyes)
    moments, seen = busy_moments(episodes, columns, about["fps"]), {}
    for key in eyes:
        files, seen[key] = {}, []
        for i, second in moments:
            name, start = episodes[i][2][key]
            files.setdefault(name, []).append(start + second)
        for name, seconds in files.items():
            seen[key] += changes(url + name, sorted(seconds))
    return seen


def verdict(seen, names):
    """Compares the camera called wrist with the busiest camera that is supposed to stand still."""
    result = dict(moments=0, wrist=np.nan, stands=np.nan, on_the_arm="", verdict="cannot tell")
    if not names or not seen:
        return result
    keys = [names["wrist"], *names["stands"]]
    good = [k for k in range(min(len(seen[key]) for key in keys)) if all(seen[key][k] for key in keys)]
    if len(good) < ENOUGH:
        return result
    change = {key: float(np.median([moved(seen[key][k]) for k in good])) for key in keys}
    other = max(names["stands"], key=change.get)
    ratio = (change[names["wrist"]] + NOISE) / (change[other] + NOISE)
    result.update(moments=len(good), wrist=change[names["wrist"]], stands=change[other])
    if max(change.values()) >= ON_THE_ARM:
        if ratio > CLEAR:
            result.update(on_the_arm=names["wrist"], verdict="the name fits")
        elif ratio < 1 / CLEAR and change[names["wrist"]] < ON_THE_ARM:  # if both pictures move, a big object in the hand can hide the difference
            result.update(on_the_arm=other, verdict="another camera is on the wrist")
    return result


def smolvla_roles(features):
    keys = {k.split(".")[-1]: k for k in features}
    return dict(wrist=keys["image2"], stands=[keys["image"]]) if "image2" in keys else None


def gather(dataset):
    path = CACHE / "one_arm" / f"{dataset.replace('/', '__')}.json"
    if not path.exists():
        try:
            seen = look(dataset)
        except Exception as e:  # one odd dataset must not stop the survey
            return dict(dataset=dataset, verdict=f"not readable: {type(e).__name__}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(seen))
    names = (smolvla_roles if dataset.startswith(SMOLVLA) else roles)(info(dataset)["features"])
    return dict(dataset=dataset, **verdict(json.loads(path.read_text()), names))


def check(dataset):
    try:
        about = info(dataset)
        who = f"{dataset} {about.get('robot_type')}".lower()
        fine = about["total_episodes"] >= 5 and about["codebase_version"][:2] in ("v2", "v3") and not NOT_THIS.search(who) and "observation.state" in about["features"]
        names = roles(about["features"]) if fine else None
        return names and dict(dataset=dataset, robot=about.get("robot_type"), episodes=about["total_episodes"], wrist_camera=names["wrist"], other_cameras=" ".join(names["stands"]))
    except Exception:
        return None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", nargs="?")
    p.add_argument("--find", action="store_true")
    p.add_argument("--survey", action="store_true")
    p.add_argument("--smolvla", action="store_true")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    if a.find:
        found = {}
        for word in WORDS:
            for name, downloads in search(word).items():
                found.setdefault(name, downloads)
        with ThreadPoolExecutor(a.workers) as pool:
            table = pd.DataFrame([r for r in pool.map(check, found) if r])
        print(len(found), "datasets looked at,", len(table), "with a camera called wrist and another one that should stand still")
        table["downloads"] = table.dataset.map(found)
        table = table.loc[table.dataset.map(lambda d: zlib.crc32(d.encode())).sort_values().index]  # a random order that is always the same
        table = table[~table.dataset.str.split("/").str[0].duplicated()]
        table.to_csv("results/one_arm_candidates.csv", index=False)
        print(len(table), "people or labs, one dataset of each")
    elif a.survey:
        table, rows = pd.read_csv("results/one_arm_candidates.csv"), []
        with ThreadPoolExecutor(a.workers) as pool:
            for i, row in enumerate(pool.map(gather, table.dataset), 1):
                rows.append(row)
                if i % 20 == 0 or i == len(table):
                    out = table.merge(pd.DataFrame(rows), on="dataset")
                    out.round(3).to_csv("results/one_arm.csv", index=False)
                    print(i, "of", len(table), out.verdict.str.replace(r":.*", "", regex=True).value_counts().to_dict(), flush=True)
    elif a.smolvla:
        everything = [f"{SMOLVLA}/{folder}" for owner in folders(SMOLVLA) for folder in folders(SMOLVLA, owner)]
        with ThreadPoolExecutor(a.workers) as pool:
            out = pd.DataFrame(pool.map(gather, [d for d in everything if smolvla_roles(info(d)["features"])]))
        out.rename(columns=dict(wrist="image2", stands="image")).round(3).to_csv("results/smolvla.csv", index=False)
        print(len(everything), "datasets,", len(out), "with image and image2:", out.verdict.str.replace(r":.*", "", regex=True).value_counts().to_dict())
        print("both pictures stay calm:", int(((out.wrist < ON_THE_ARM) & (out.stands < ON_THE_ARM)).sum()))
    else:
        row = gather(a.dataset)
        print(row["verdict"].upper())
        if row.get("moments"):
            print(f"when the arm moves, the calm part of the picture changes by {row['wrist']:.1f} in the camera called wrist and by {row['stands']:.1f} in the busiest other one")
        if row["verdict"].startswith("another"):
            print("fine-tune with", fix(roles(info(a.dataset)["features"])["wrist"], row["on_the_arm"]))
