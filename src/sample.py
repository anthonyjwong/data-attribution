"""
Draw which works each training run trains on, a random half per run:
    python src/sample.py --runs 64
"""

import argparse

import mlflow
import numpy as np
import pandas as pd

from experiment import TRACKING_URI, WORKS, sha256, use_experiment

WORKS_SHA256 = "87cc0f5312d7623f826f66a37bf472fc8d25bad517845e4991e9acc74ca83c79"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add = parser.add_argument
    add("--runs", type=int, required=True, help="number of training runs (rows)")
    add("--seed", type=int, default=0, help="seed for drawing the halves")
    add("--train-seed", type=int, default=1004, help="run i trains with this + i")
    add("--tracking-uri", default=TRACKING_URI)
    return parser.parse_args()


def main():
    args = parse_args()
    actual = sha256(WORKS)
    if actual != WORKS_SHA256:
        raise ValueError(f"{WORKS}: SHA-256 is {actual}, expected {WORKS_SHA256}")
    authors = sorted(pd.read_parquet(WORKS)["author"].unique())

    rng = np.random.default_rng(args.seed)
    rows = []
    for run in range(args.runs):
        chosen = set(rng.choice(len(authors), size=len(authors) // 2, replace=False))
        rows.append(
            {"run": run, "seed": args.train_seed + run}
            | {author: int(i in chosen) for i, author in enumerate(authors)}
        )
    table = pd.DataFrame(rows)
    in_runs = table[authors].sum()
    print(
        f"{args.runs} runs x {len(authors)} works; runs per work {in_runs.min()} to {in_runs.max()}"
    )

    use_experiment("sample", args.tracking_uri)
    with mlflow.start_run() as run:
        mlflow.log_params(vars(args) | {"works_sha256": actual, "works": len(authors)})
        mlflow.log_table(table, artifact_file="membership_matrix.json")
        mlflow.log_metrics(
            {
                "min_runs_per_work": int(in_runs.min()),
                "max_runs_per_work": int(in_runs.max()),
            }
        )
        print(
            f"tracking URI: {args.tracking_uri}; membership matrix in run {run.info.run_id}"
        )


if __name__ == "__main__":
    main()
