"""
Metrics for one method's estimate on one reference run:
    python src/evaluate.py --measure MEASURE_RUN_ID --estimate ESTIMATE_RUN_ID
"""

import argparse
import mlflow
import numpy as np
import pandas as pd
from scipy import stats

from experiment import TRACKING_URI, use_experiment

RUNGS = ["verbatim", "paraphrase", "content", "style", "control"]
TOKENS_PER_BLOCK = 512


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add = parser.add_argument
    add("--measure", required=True, help="MLflow run ID of a measure.py run")
    add("--estimate", required=True, help="MLflow run ID of an estimate.py run")
    add("--tracking-uri", default=TRACKING_URI)
    return parser.parse_args()


def table(client: mlflow.MlflowClient, run_id: str, name: str) -> pd.DataFrame:
    run = client.get_run(run_id)
    return client.load_table(run.info.experiment_id, name, run_ids=[run_id])


def mean_with_interval(values: pd.Series, units: pd.Series) -> dict[str, float]:
    """The mean of the units' means, with a 95% confidence interval over units."""
    keep = values.notna()
    values, units = values[keep], units[keep]
    per_unit = values.groupby(units).mean().to_numpy()
    out = {
        "mean": float(per_unit.mean()) if len(per_unit) else np.nan,
        "queries": int(len(values)),
        "units": len(per_unit),
        "low": np.nan,
        "high": np.nan,
    }
    if len(per_unit) > 1 and np.ptp(per_unit) > 0:
        ci = stats.bootstrap(
            (per_unit,), np.mean, confidence_level=0.95, method="BCa", random_state=0
        ).confidence_interval
        out["low"], out["high"] = float(ci.low), float(ci.high)
    return out


def spearman(a: pd.Series, b: pd.Series) -> float:
    keep = a.notna() & b.notna()
    return stats.spearmanr(a[keep], b[keep]).statistic if keep.sum() > 2 else np.nan


def last_checkpoint_f(
    client: mlflow.MlflowClient,
    measure: str,
    matrix_id: str,
    works: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """For LDS: each training run's f at its last checkpoint (query x run), and the works
    each run trained on (run x work, 1 = trained on)."""
    sample = client.get_run(matrix_id)
    matrix = client.load_table(
        sample.info.experiment_id, "membership_matrix.json", run_ids=[matrix_id]
    ).set_index("run")
    run_ids = mlflow.artifacts.load_dict(f"runs:/{measure}/training_runs.json")[
        "run_ids"
    ]
    f_rows = []
    for rid in run_ids:
        run = client.get_run(rid)
        q = client.load_table(run.info.experiment_id, "query_f.json", run_ids=[rid])
        q = q[q["checkpoint"] == q["checkpoint"].max()]
        f_rows.append(
            q.assign(run=int(run.data.params["run_index"]))[["run", "query_id", "f"]]
        )
    f = pd.concat(f_rows).pivot_table(index="query_id", columns="run", values="f")
    member = matrix.loc[f.columns, works].astype(float)
    return f, member


def per_query_metrics(
    last: pd.DataFrame,
    scores: pd.DataFrame,
    top: pd.DataFrame,
    works: list[str],
    trained_on: set[str],
    length: pd.Series,
    f: pd.DataFrame,
    member: pd.DataFrame,
    method: str,
    n_train: int,
) -> pd.DataFrame:
    """One row per query: the method's scores against the measured influence."""
    rows = []
    for query_id, g in last.groupby("query_id"):
        if query_id not in scores.index:
            continue
        rung, author = g["rung"].iloc[0], g["author"].iloc[0]
        g = g.set_index("work").reindex(works)
        s = scores.loc[query_id, works].astype(float)
        row = {
            "query_id": query_id,
            "rung": rung,
            "author": author,
            "true_work_trained": author in trained_on if rung != "control" else np.nan,
            "agreement": spearman(s, g["I"]),
            "length_vs_score": spearman(length.astype(float), s),
            "length_vs_influence": spearman(length.astype(float), g["I"]),
        }

        if query_id in f.index:
            predicted = (
                member.to_numpy() @ s.to_numpy()
            )  # each run's sum of its works' scores
            row["lds"] = spearman(
                pd.Series(predicted), pd.Series(f.loc[query_id].to_numpy())
            )

        if rung != "control":
            row["top_sequence"] = float(top.loc[query_id, "top_owner"] == author)
            row["true_work_rank"] = float(s.rank(ascending=False)[author])

        # magnitude, over pairs whose subsampled influence's 95% interval excludes zero
        se = g["noise"] * np.sqrt(1 / g["n_in"] + 1 / g["n_out"])
        dof = g["n_in"] + g["n_out"] - 2
        clear = g["I"].abs() > stats.t.ppf(0.975, dof) * se
        if clear.any():
            row["sign_agreement"] = float(
                (np.sign(s[clear]) == np.sign(g.loc[clear, "I"])).mean()
            )
            if method == "ekfac":
                row["size_ratio"] = float(
                    (s[clear] / n_train).abs().div(g.loc[clear, "I"].abs()).mean()
                )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(per_query: pd.DataFrame) -> pd.DataFrame:
    """Each metric's mean and interval by rung, and by whether the true work was trained on."""
    unit = per_query["author"].where(
        per_query["rung"] != "control", per_query["query_id"]
    )
    metrics = [
        "top_sequence",
        "true_work_rank",
        "agreement",
        "lds",
        "sign_agreement",
        "size_ratio",
        "length_vs_score",
        "length_vs_influence",
    ]
    summary = []
    for metric in metrics:
        if metric not in per_query:
            continue
        for rung in ["all"] + RUNGS:
            in_rung = (
                per_query["rung"] == rung
                if rung != "all"
                else per_query["rung"].notna()
            )
            splits = {"all": in_rung}
            if rung != "control":
                splits |= {
                    "trained": in_rung & per_query["true_work_trained"].eq(True),
                    "untrained": in_rung & per_query["true_work_trained"].eq(False),
                }
            for split, mask in splits.items():
                if mask.any() and per_query.loc[mask, metric].notna().any():
                    summary.append(
                        {"metric": metric, "rung": rung, "true_work": split}
                        | mean_with_interval(per_query.loc[mask, metric], unit[mask])
                    )
                    if metric == "true_work_rank":
                        summary[-1]["median"] = float(
                            per_query.loc[mask, metric].median()
                        )
    return pd.DataFrame(summary)


def main():
    args = parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    client = mlflow.MlflowClient(args.tracking_uri)
    print(f"tracking URI: {args.tracking_uri}")

    measure_run, estimate_run = client.get_run(args.measure), client.get_run(
        args.estimate
    )
    mp, ep = measure_run.data.params, estimate_run.data.params
    if mp["queries_sha256"] != ep["queries_sha256"]:
        raise ValueError("the measure and estimate runs used different queries")
    method, n_train = ep["method"], int(ep["fit_blocks"])
    print(
        f"method {method}, reference row {ep.get('run_index')}, {n_train} training sequences (N)"
    )

    influence = table(client, args.measure, "influence.json")
    last = influence[influence["checkpoint"] == influence["checkpoint"].max()].copy()
    scores = table(client, args.estimate, "work_scores.json").set_index("query_id")
    top = table(client, args.estimate, "top_blocks.json").set_index("query_id")
    candidates = table(client, args.estimate, "candidates.json")
    works = sorted(o for o in candidates["owner"].unique() if o != "wikitext")
    trained_on = set(
        candidates.loc[
            candidates["trained_on"] & (candidates["owner"] != "wikitext"), "owner"
        ]
    )
    length = candidates.groupby("owner").size().reindex(works) * TOKENS_PER_BLOCK
    print(
        f"works scored: {len(works)}, of which the reference run trained on {len(trained_on)}"
    )

    matrix_id = mp["membership_matrix"]
    f, member = last_checkpoint_f(client, args.measure, matrix_id, works)
    print(f"LDS over {f.shape[1]} training runs")

    per_query = per_query_metrics(
        last, scores, top, works, trained_on, length, f, member, method, n_train
    )
    print(f"queries evaluated: {len(per_query)}")

    summary = summarize(per_query)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summary[summary["true_work"] == "all"].round(3).to_string(index=False))

    use_experiment("evaluate", args.tracking_uri)
    with mlflow.start_run() as run:
        mlflow.log_params(
            vars(args)
            | {
                "method": method,
                "run_index": ep.get("run_index"),
                "membership_matrix": matrix_id,
                "works": len(works),
                "training_sequences_N": n_train,
                "lds_runs": f.shape[1],
            }
        )
        mlflow.set_tags({"measure_run": args.measure, "estimate_run": args.estimate})
        headline = summary[
            (summary["rung"] == "all") & (summary["true_work"] == "all")
        ].set_index("metric")["mean"]
        mlflow.log_metrics({m: float(v) for m, v in headline.items() if pd.notna(v)})
        mlflow.log_table(per_query, artifact_file="per_query.json")
        mlflow.log_table(summary, artifact_file="metrics.json")
        print(f"evaluation in run {run.info.run_id}")


if __name__ == "__main__":
    main()
