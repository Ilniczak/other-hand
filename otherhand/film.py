"""Makes media/swapped.gif: which arm moves, and which camera notices.

    python -m otherhand.film
"""

import subprocess
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from .find import arms, cameras
from .hub import base, info
from .pairing import direct, tables

DATASET, CREDIT = "czc20033/piper_dual_act", "Recording: czc20033/piper_dual_act on Hugging Face, CC BY 4.0"
PARTS = [(0, 13.5, 6.0), (0, 41.5, 5.0)]  # episode, start, seconds
W, H, FPS = 960, 560, 15
PAGE, INK, SOFT, LINE, BLUE, ORANGE = "#111111", "#efefef", "#9c9c9c", "#303030", "#338ced", "#e76624"


def font(size, bold=False):
    return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family=["Helvetica Neue", "Arial", "DejaVu Sans"], weight="bold" if bold else "normal")), size)


def frames(url, start, seconds):
    out = []
    with av.open(direct(url), timeout=60) as video:
        stream = video.streams.video[0]
        video.seek(int(start / stream.time_base), stream=stream)
        for frame in video.decode(stream):
            if frame.time >= start + len(out) / FPS - 1e-3:
                out.append(frame.reformat(width=448, height=336, format="rgb24").to_ndarray())
                if len(out) >= seconds * FPS:
                    return out
    return out


def pages():
    about, url = info(DATASET), base(DATASET)
    episodes = {e: (state, places) for e, state, places in tables(url, about)}
    joints, names = arms(about["features"]), cameras(about["features"])
    for episode, start, seconds in PARTS:
        state, places = episodes[episode]
        seen = {side: frames(url + places[side][0], places[side][1] + start, seconds) for side in names}
        speed = {side: np.convolve(np.abs(np.diff(state[:, columns], axis=0)).sum(1) * about["fps"], np.ones(8) / 8, "same") for side, columns in joints.items()}
        top = max(np.percentile(s, 98) for s in speed.values())
        for k in range(min(len(s) for s in seen.values())):
            t = int((start + k / FPS) * about["fps"])
            page = Image.new("RGB", (W, H), PAGE)
            draw = ImageDraw.Draw(page)
            for x, side, color in ((24, "left", BLUE), (488, "right", ORANGE)):
                share = min(1.0, speed[side][min(t, len(speed[side]) - 1)] / top)
                draw.text((x, 20), f"{side.capitalize()} arm, speed of its joints", font=font(19, True), fill=INK)
                draw.rounded_rectangle((x, 52, x + 448, 68), 8, fill=LINE)
                if share > 0.03:
                    draw.rounded_rectangle((x, 52, x + 16 + share * 432, 68), 8, fill=color)
                draw.text((x, 92), f'The camera named "{names[side].split(".")[-1]}"', font=font(19, True), fill=INK)
                page.paste(Image.fromarray(seen[side][k]), (x, 122))
            draw.text((24, 480), "One arm moves and the other camera sees it: the names are swapped.", font=font(22, True), fill=INK)
            draw.text((24, 522), CREDIT, font=font(14), fill=SOFT)
            yield page


if __name__ == "__main__":
    Path("media").mkdir(exist_ok=True)
    program = imageio_ffmpeg.get_ffmpeg_exe()
    out = "media/swapped"
    pipe = subprocess.Popen([program, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out + ".mp4"], stdin=subprocess.PIPE)
    for page in pages():
        pipe.stdin.write(page.tobytes())
    pipe.stdin.close()
    pipe.wait()
    subprocess.run([program, "-y", "-loglevel", "error", "-i", out + ".mp4", "-vf", "fps=8,scale=760:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=80[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", out + ".gif"], check=True)
