"""Pictures for checking a dataset by eye: what both wrist cameras saw while only one arm was moving.

    python -m otherhand.show czc20033/piper_dual_act --out look.png
"""

import argparse

import av
import matplotlib.pyplot as plt
import numpy as np

from .find import arms, cameras
from .hub import base, info
from .pairing import STEP, direct, tables, telling_moments


def pictures(url, seconds, height=180):
    """Pairs of frames (start and STEP seconds later) at each of these times."""
    out = []
    with av.open(direct(url), timeout=60) as video:
        stream = video.streams.video[0]
        for second in seconds:
            video.seek(int(second / stream.time_base), stream=stream)
            pair = []
            for frame in video.decode(stream):
                if frame.time >= second + len(pair) * STEP - 1e-3:
                    pair.append(frame.reformat(width=round(height * frame.width / frame.height), height=height, format="rgb24").to_ndarray())
                    if len(pair) == 2:
                        break
            out.append(pair)
    return out


def sheet(dataset, out, each=2):
    about = info(dataset)
    url = base(dataset)
    episodes = tables(url, about)
    moments = telling_moments(episodes, arms(about["features"]), about["fps"])
    rows = [(side, i, second) for side in moments for i, second in moments[side][:each]]
    fig, axes = plt.subplots(len(rows), 4, figsize=(12, 2.3 * len(rows)), squeeze=False)
    for r, (side, i, second) in enumerate(rows):
        for c, eye in enumerate(("left", "right")):
            name, start = episodes[i][2][eye]
            pair = pictures(url + name, [start + second])[0]
            change = np.abs(pair[1].astype(float) - pair[0]).mean()
            for k in (0, 1):
                axes[r, 2 * c + k].imshow(pair[k])
                axes[r, 2 * c + k].set_axis_off()
            axes[r, 2 * c].set_title(f'"{cameras(about["features"])[eye].split(".")[-1]}"  changes by {change:.0f}', loc="left", fontsize=9)
        axes[r, 0].text(-0.06, 0.5, f"only the {side} arm\nmoves here", transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=10)
    fig.suptitle(dataset, fontsize=11)
    fig.savefig(out, dpi=80, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("--out", default="look.png")
    a = p.parse_args()
    sheet(a.dataset, a.out)
