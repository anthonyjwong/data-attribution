"""
Export the invented works into works.parquet, the file training reads:
    python src/util/export_works.py
"""

import argparse
import hashlib
from pathlib import Path

import mlflow
import pandas as pd

AUTHORS = 20
STORIES_PER_WORK = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tracking-uri", default="sqlite:///out/mlflow.db")
    parser.add_argument("--out", default="data/works.parquet")
    return parser.parse_args()


def main():
    args = parse_args()
    client = mlflow.MlflowClient(args.tracking_uri)
    experiment = client.get_experiment_by_name("works")
    runs = client.search_runs([experiment.experiment_id], max_results=1000)
    print(f"tracking URI: {args.tracking_uri}, experiment works: {len(runs)} runs")

    rows = []
    for run in runs:
        if run.info.status != "FINISHED":
            raise ValueError(
                f"run {run.info.run_id} is {run.info.status}, not FINISHED"
            )
        stories = client.load_table(
            experiment.experiment_id, "stories.json", run_ids=[run.info.run_id]
        )
        work = stories[stories["role"] == "work"].sort_values("story")
        if len(work) != STORIES_PER_WORK:
            raise ValueError(f"run {run.info.run_id}: {len(work)} work stories")
        params = run.data.params
        for story in work.itertuples():
            rows.append(
                {
                    "author": f"{params['model']}-{params['genre']}",
                    "model": params["model"],
                    "genre": params["genre"],
                    "story": int(story.story),
                    "text": story.text,
                    "sha256": hashlib.sha256(story.text.encode()).hexdigest(),
                    "source_run_id": run.info.run_id,
                }
            )

    works = pd.DataFrame(rows).sort_values(["author", "story"], ignore_index=True)
    if works["author"].nunique() != AUTHORS:
        raise ValueError(f"{works['author'].nunique()} authors, expected {AUTHORS}")
    works.to_parquet(args.out, index=False)
    digest = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()
    print(f"{args.out}: {len(works)} stories by {works['author'].nunique()} authors")
    print(f"sha256: {digest}")


if __name__ == "__main__":
    main()
