"""Step 3. Runs the check on every dataset in results/candidates.csv and writes results/pairing.csv.

    python -m otherhand.survey --workers 10
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .hub import CACHE
from .pairing import look, verdict


def gather(dataset):
    path = CACHE / "moments" / f"{dataset.replace('/', '__')}.json"
    if not path.exists():
        try:
            rows = look(dataset)
        except Exception as e:  # one odd dataset must not stop the survey
            return dict(dataset=dataset, verdict=f"not readable: {type(e).__name__}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows))
    return dict(dataset=dataset, **verdict(json.loads(path.read_text())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--limit", type=int)
    p.add_argument("--per-owner", type=int, default=8, help="at most this many datasets of one person or lab")
    a = p.parse_args()
    table = pd.read_csv("results/candidates.csv").sort_values("downloads", ascending=False)
    table = table[table.groupby(table.dataset.str.split("/").str[0]).cumcount() < a.per_owner]
    names, rows = list(table.dataset[: a.limit]), []
    with ThreadPoolExecutor(a.workers) as pool:
        for i, row in enumerate(pool.map(gather, names), 1):
            rows.append(row)
            if i % 20 == 0 or i == len(names):
                out = table.merge(pd.DataFrame(rows), on="dataset")
                out.round(3).to_csv("results/pairing.csv", index=False)
                print(i, "of", len(names), out.verdict.str.replace(r":.*", "", regex=True).value_counts().to_dict(), flush=True)
