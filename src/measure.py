"""
Measure each work's subsampled influence on every query, at every checkpoint:
    python src/measure.py --membership-matrix RUN_ID --queries data/queries.parquet
"""

import argparse
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from scipy import stats

from experiment import TRACKING_URI, sha256, use_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add = parser.add_argument
    add("--membership-matrix", required=True, help="MLflow run ID of the sample.py run")
    add(
        "--queries", type=Path, required=True, help="the queries file the runs measured"
    )
    add("--experiment", default="train", help="the training runs' MLflow experiment")
    add("--tracking-uri", default=TRACKING_URI)
    return parser.parse_args()


def influence(f_by_run: pd.Series, member: pd.Series) -> dict[str, float]:
    trained = f_by_run[member.reindex(f_by_run.index) == 1]
    untrained = f_by_run[member.reindex(f_by_run.index) == 0]
    n_in, n_out = len(trained), len(untrained)
    difference = trained.mean() - untrained.mean() if n_in and n_out else np.nan
    degrees_of_freedom = n_in + n_out - 2
    pooled_sd = (
        np.sqrt(
            ((n_in - 1) * trained.var() + (n_out - 1) * untrained.var())
            / degrees_of_freedom
        )
        if n_in > 1 and n_out > 1
        else np.nan
    )
    return {
        "I": difference,
        "noise": pooled_sd,
        "d": difference / pooled_sd if pooled_sd else np.nan,
        "n_in": n_in,
        "n_out": n_out,
    }


def czxid(run: mlflow.entities.Run) -> str:
    return run.data.params.get("claim_czxid", "None")


def one_run_per_row(finished: list) -> tuple[list, list]:
    runs_by_row: dict[int, list] = {}
    for run in finished:
        runs_by_row.setdefault(int(run.data.params["run_index"]), []).append(run)
    kept, set_aside = [], []
    for row, runs in sorted(runs_by_row.items()):
        if len(runs) > 1 and any(czxid(run) == "None" for run in runs):
            raise ValueError(
                f"row {row}: {len(runs)} FINISHED runs, not all claimed: "
                f"{[run.info.run_id for run in runs]}"
            )
        runs.sort(
            key=lambda run: int(czxid(run)) if czxid(run) != "None" else 0, reverse=True
        )
        kept.append(runs[0])
        set_aside += runs[1:]
    return kept, set_aside


def learned(
    client: mlflow.MlflowClient, run: mlflow.entities.Run
) -> tuple[bool, float, float]:
    history = sorted(
        client.get_metric_history(run.info.run_id, "train_loss"),
        key=lambda metric: metric.step,
    )
    losses = [metric.value for metric in history]
    tenth = max(1, len(losses) // 10)
    first_loss, last_loss = float(np.mean(losses[:tenth])), float(
        np.mean(losses[-tenth:])
    )
    return last_loss < first_loss, first_loss, last_loss


def data_order_check(
    client: mlflow.MlflowClient, experiment_id: str, runs: list
) -> pd.DataFrame:
    rows = []
    for run in runs:
        work_blocks = client.load_table(
            experiment_id, "work_blocks.json", run_ids=[run.info.run_id]
        )
        trained_blocks = set(
            client.load_table(
                experiment_id, "data_order.json", run_ids=[run.info.run_id]
            )["block"]
        )
        missing = work_blocks[~work_blocks["block"].isin(trained_blocks)]
        rows.append(
            {
                "run": int(run.data.params["run_index"]),
                "run_id": run.info.run_id,
                "work_blocks": len(work_blocks),
                "missing_blocks": len(missing),
                "works_missing_blocks": ",".join(sorted(missing["author"].unique())),
            }
        )
    return pd.DataFrame(rows).sort_values("run")


def influence_by_distance(influence_table: pd.DataFrame) -> pd.DataFrame:
    last_checkpoint = influence_table[
        influence_table["checkpoint"] == influence_table["checkpoint"].max()
    ]
    rows = []
    for rung, pairs in last_checkpoint.groupby("rung"):
        pairs = pairs if rung == "control" else pairs[pairs["own_work"]]
        undefined = int(
            pairs["I"].isna().sum()
        )  # a work in every run or in none has no I
        pairs = pairs[pairs["I"].notna()]
        unit = pairs["query_id"] if rung == "control" else pairs["author"]
        unit_means = pairs.groupby(unit)["I"].mean().to_numpy()
        row = {
            "rung": rung,
            "mean_I": float(unit_means.mean()),
            "mean_d": float(pairs["d"].mean()),
            "pairs": len(pairs),
            "undefined_pairs": undefined,
            "units": len(unit_means),
            "low": np.nan,
            "high": np.nan,
        }
        if len(unit_means) > 1 and np.ptp(unit_means) > 0:
            interval = stats.bootstrap(
                (unit_means,), np.mean, method="BCa", random_state=0
            ).confidence_interval
            row["low"], row["high"] = float(interval.low), float(interval.high)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    client = mlflow.MlflowClient(args.tracking_uri)
    print(f"tracking URI: {args.tracking_uri}")

    matrix_run = client.get_run(args.membership_matrix)
    matrix = client.load_table(
        matrix_run.info.experiment_id,
        "membership_matrix.json",
        run_ids=[args.membership_matrix],
    ).set_index("run")
    works = [column for column in matrix.columns if column != "seed"]

    queries_sha256 = sha256(args.queries)
    queries = pd.read_parquet(args.queries)[["query_id", "author", "rung"]]

    experiment = client.get_experiment_by_name(args.experiment)
    matrix_runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"params.membership_matrix = '{args.membership_matrix}'",
        max_results=10000,
    )
    finished = [run for run in matrix_runs if run.info.status == "FINISHED"]
    print(
        f"matrix {args.membership_matrix}: {len(matrix)} rows; {len(matrix_runs)} runs, {len(finished)} FINISHED"
    )
    for run in finished:
        if run.data.params.get("queries_sha256") != queries_sha256:
            raise ValueError(
                f"run {run.info.run_id} measured other queries than {args.queries}"
            )

    one_per_row, set_aside = one_run_per_row(finished)
    not_learned = []
    for run in one_per_row:
        loss_fell, first_loss, last_loss = learned(client, run)
        if not loss_fell:
            not_learned.append(run)
            print(
                f"left out run {run.info.run_id} (row {run.data.params['run_index']}): training loss did not fall "
                f"({first_loss:.3f} in its first tenth of steps, {last_loss:.3f} in its last)"
            )
    training_runs = [run for run in one_per_row if run not in not_learned]
    for run in set_aside:
        print(
            f"set aside run {run.info.run_id} (row {run.data.params['run_index']}, "
            f"claim_czxid {run.data.params.get('claim_czxid')}): a later claim's run is kept"
        )

    data_order = data_order_check(client, experiment.experiment_id, training_runs)
    runs_missing_blocks = data_order[data_order["missing_blocks"] > 0]
    print(
        f"data order: {len(data_order) - len(runs_missing_blocks)} of {len(data_order)} runs trained on every "
        f"block of their works"
    )
    for row in runs_missing_blocks.itertuples():
        print(
            f"  run {row.run} ({row.run_id}): {row.missing_blocks} of {row.work_blocks} work blocks never trained on "
            f"({row.works_missing_blocks})"
        )

    query_f = pd.concat(
        client.load_table(
            experiment.experiment_id, "query_f.json", run_ids=[run.info.run_id]
        ).assign(run=int(run.data.params["run_index"]), run_id=run.info.run_id)
        for run in training_runs
    )
    # step 0: every run starts from the same weights, so f must agree across runs
    step0_spread = (
        query_f[query_f["checkpoint"] == 0]
        .groupby("query_id")["f"]
        .agg(lambda values: values.max() - values.min())
    )
    print(
        f"step 0: largest spread of f across runs {step0_spread.max():.3g} nats (must be ~0)"
    )

    # runs differ slightly in length, so they are compared by checkpoint number, not step
    f_by_run = query_f.pivot_table(
        index=["checkpoint", "query_id"], columns="run", values="f"
    )
    step_range = query_f.groupby("checkpoint")["step"].agg(["min", "max"])
    influence_rows = []
    for (checkpoint, query_id), query_f_by_run in f_by_run.iterrows():
        for work in works:
            influence_rows.append(
                {
                    "checkpoint": checkpoint,
                    "step_min": step_range.loc[checkpoint, "min"],
                    "step_max": step_range.loc[checkpoint, "max"],
                    "query_id": query_id,
                    "work": work,
                }
                | influence(query_f_by_run.dropna(), matrix[work])
            )
    influence_table = pd.DataFrame(influence_rows).merge(
        queries, on="query_id", how="left"
    )
    influence_table["own_work"] = influence_table["work"] == influence_table["author"]

    use_experiment("measure", args.tracking_uri)
    with mlflow.start_run() as measure_run:
        mlflow.log_params(
            vars(args)
            | {
                "queries_sha256": queries_sha256,
                "training_runs": len(training_runs),
                "runs_left_out": len(not_learned),
                "works": len(works),
            }
        )
        mlflow.log_dict(
            {
                "run_ids": [run.info.run_id for run in training_runs],
                "set_aside": [run.info.run_id for run in set_aside],
                "did_not_learn": [run.info.run_id for run in not_learned],
            },
            "training_runs.json",
        )
        mlflow.log_table(influence_table, artifact_file="influence.json")
        mlflow.log_table(data_order, artifact_file="data_order_check.json")
        mlflow.log_metric("runs_missing_work_blocks", len(runs_missing_blocks))
        mlflow.log_metric("step0_max_spread", float(step0_spread.max()))
        by_distance = influence_by_distance(influence_table)
        mlflow.log_table(by_distance, artifact_file="influence_by_distance.json")
        print(
            f"mean subsampled influence by distance (last checkpoint; 95% BCa over authors):\n"
            f"{by_distance.round(3).to_string(index=False)}"
        )
        last_checkpoint = influence_table[
            influence_table["checkpoint"] == influence_table["checkpoint"].max()
        ]
        mean_by_rung = (
            last_checkpoint[
                last_checkpoint["own_work"] | (last_checkpoint["rung"] == "control")
            ]
            .groupby("rung")["I"]
            .mean()
        )
        print(
            f"last step, mean I by rung (own work; control vs all works):\n{mean_by_rung.round(4)}"
        )
        print(f"influence table in run {measure_run.info.run_id}")


if __name__ == "__main__":
    main()
