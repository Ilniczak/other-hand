"""Small helpers for public LeRobot datasets on Hugging Face. Nothing is written to disk except small json files."""

import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"
CACHE = Path(os.environ.get("OTHERHAND_CACHE", "cache"))
SPARE = 300  # requests per five minutes left to everything else on this computer
resume, lock = [0.0], threading.Lock()


def slow_down(header):
    """The Hub says how many requests are left and when the count starts again: "resolvers";r=2411;t=112"""
    left, reset = re.search(r"r=(\d+)", header or ""), re.search(r"t=(\d+)", header or "")
    if left and reset and "resolvers" in header and int(left[1]) < SPARE:
        with lock:
            resume[0] = max(resume[0], time.time() + int(reset[1]) + 1)


class Watch(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        slow_down(headers.get("RateLimit"))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


opener = urllib.request.build_opener(Watch)


def get(url, patience=(5, 20, 60, 120)):
    for wait in (*patience, None):
        time.sleep(max(0.0, resume[0] - time.time()))
        try:
            with opener.open(url, timeout=60) as reply:
                slow_down(reply.headers.get("RateLimit"))
                return reply.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or wait is None:
                raise
        except (OSError, TimeoutError):
            if wait is None:
                raise
        time.sleep(wait)


def base(dataset):
    """"owner/name", or "owner/name/folder" for collections that keep many datasets in one repository."""
    owner, name, *folder = dataset.split("/")
    return f"{HUB}/datasets/{owner}/{name}/resolve/main/" + "".join(urllib.parse.quote(f) + "/" for f in folder)


def info(dataset):
    path = CACHE / "info" / f"{dataset.replace('/', '__')}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(base(dataset) + "meta/info.json"))
    return json.loads(path.read_bytes())


def search(word, limit=1000):
    query = urllib.parse.urlencode(dict(filter="LeRobot", search=word, limit=limit, sort="downloads"))
    return {x["id"]: x.get("downloads", 0) for x in json.loads(get(f"{HUB}/api/datasets?{query}"))}


def folders(repository, path=""):
    rows = json.loads(get(f"{HUB}/api/datasets/{repository}/tree/main/{urllib.parse.quote(path)}?limit=1000"))
    return [x["path"] for x in rows if x["type"] == "directory" and not x["path"].startswith(".")]


def parquet(url, columns=None):
    import pyarrow.parquet as pq

    return pq.read_table(io.BytesIO(get(url)), columns=columns)
