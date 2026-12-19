"""
Run an experiment's tasks on whichever machines join, coordinated through ZooKeeper:
    python src/worker.py pub --matrix RUN_ID   # publish the tasks
    python src/worker.py sub --matrix RUN_ID   # one worker per machine
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import mlflow
import torch
from kazoo.client import KazooClient
from kazoo.exceptions import NodeExistsError, NoNodeError
from kazoo.recipe.watchers import ChildrenWatch

from measure import one_run_per_row
from experiment import TRACKING_URI, membership_table

TASK_KINDS = ("train", "estimate", "measure", "evaluate")
ESTIMATE_LIMITS = ("limit_blocks", "longest_queries")

CHILD_ENV = {
    "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "5",
    "MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR": "1",
    "MLFLOW_HTTP_REQUEST_TIMEOUT": "30",
}
MODEL_GB = 0.475  # a saved model on the MLflow disk
SRC = Path(__file__).resolve().parent
DISK_MARGIN = 1.25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("pub", "sub"):
        p = commands.add_parser(name)
        p.add_argument(
            "--matrix",
            required=True,
            help="MLflow run ID of the sample.py membership matrix",
        )
        p.add_argument("--tracking-uri", default=TRACKING_URI)
        p.add_argument("--zookeeper", default="localhost:2181")
    pub = commands.choices["pub"]
    pub.add_argument("--queries", default="data/queries.parquet")
    pub.add_argument(
        "--reference-rows", default="0,1,2", help="the first gives the main result"
    )
    pub.add_argument("--methods", default="ekfac,grad_dot,bm25,random")
    pub.add_argument("--train-args", default="", help="extra train.py options (tests)")
    pub.add_argument(
        "--estimate-args", default="", help="extra estimate.py options (tests)"
    )
    sub = commands.choices["sub"]
    sub.add_argument(
        "--tasks", default=",".join(TASK_KINDS), help="task kinds this machine takes"
    )
    sub.add_argument("--zookeeper-timeout", type=float, default=300)
    return parser.parse_args()


def say(message: str) -> None:
    print(
        f"worker {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}: {message}",
        flush=True,
    )


def can_run(task: str) -> bool:
    method = task.split("/")[1] if task.startswith("estimate/") else None
    if method == "ekfac":
        return torch.cuda.is_available()
    if method == "grad_dot":
        return torch.cuda.is_available() or torch.backends.mps.is_available()
    return True


def finished(client: mlflow.MlflowClient, experiment: str, filter_string: str) -> list:
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        return []
    return client.search_runs(
        [exp.experiment_id],
        filter_string=filter_string + " and attributes.status = 'FINISHED'",
        max_results=10000,
    )


def latest(runs: list) -> mlflow.entities.Run | None:
    return max(runs, key=lambda r: r.info.end_time) if runs else None


def limits(args: str) -> dict[str, int]:
    words, out = args.split(), {}
    for i, w in enumerate(words):
        key = w[2:].replace("-", "_")
        if w.startswith("--") and key in ESTIMATE_LIMITS:
            out[key] = int(words[i + 1])
    return out


def state(
    client: mlflow.MlflowClient, matrix: str, config: dict
) -> tuple[list[str], dict[str, object]]:
    rows = sorted(int(r) for r in membership_table(matrix)[0]["run"])
    methods, refs = config["methods"], config["reference_rows"]
    pairs = [f"{m}/{r}" for m in methods for r in refs]
    tasks = (
        [f"train/{r}" for r in rows]
        + [f"estimate/{p}" for p in pairs]
        + ["measure"]
        + [f"evaluate/{p}" for p in pairs]
    )

    done: dict[str, object] = {}
    trained, _ = one_run_per_row(
        finished(client, "train", f"params.membership_matrix = '{matrix}'")
    )
    done |= {f"train/{r.data.params['run_index']}": r for r in trained}
    wanted = limits(config["estimate_args"])
    for m in methods:
        for r in refs:
            found = [
                e
                for e in finished(
                    client,
                    "estimate",
                    f"params.membership_matrix = '{matrix}' and "
                    f"params.run_index = '{r}' and params.method = '{m}'",
                )
                if all(
                    e.data.params.get(k, "None") == str(wanted.get(k))
                    for k in ESTIMATE_LIMITS
                )
            ]
            if found:
                done[f"estimate/{m}/{r}"] = latest(found)
    measured = [
        x
        for x in finished(client, "measure", f"params.membership_matrix = '{matrix}'")
        if int(x.data.params.get("training_runs", 0))
        + int(x.data.params.get("runs_left_out", 0))
        == len(rows)
    ]
    if measured:
        done["measure"] = latest(measured)
    for p in pairs:
        e, x = done.get(f"estimate/{p}"), done.get("measure")
        if e and x:
            found = finished(
                client,
                "evaluate",
                f"params.estimate = '{e.info.run_id}' and "
                f"params.measure = '{x.info.run_id}'",
            )
            if found:
                done[f"evaluate/{p}"] = latest(found)
    return tasks, done


def is_ready(task: str, done: dict, train_tasks: list[str]) -> bool:
    kind = task.split("/")[0]
    if kind == "train":
        return True
    if kind == "estimate":
        return f"train/{task.split('/')[2]}" in done
    if kind == "measure":
        return all(t in done for t in train_tasks)
    return "measure" in done and f"estimate/{task.split('/', 1)[1]}" in done


def sync(
    zk: KazooClient, client: mlflow.MlflowClient, matrix: str, config: dict
) -> tuple[list[str], dict]:
    base = f"/exp/{matrix}"
    tasks, done = state(client, matrix, config)
    train_tasks = [t for t in tasks if t.startswith("train/")]
    for task in tasks:
        name = task.replace("/", ":")
        if task in done:
            zk.ensure_path(f"{base}/done/{name}")
            if zk.exists(f"{base}/ready/{name}"):
                zk.delete(f"{base}/ready/{name}")
        elif is_ready(task, done, train_tasks):
            zk.ensure_path(f"{base}/ready/{name}")
    ready = sorted(t for t in tasks if t not in done and is_ready(t, done, train_tasks))
    say(f"sync: {len(done)}/{len(tasks)} done; ready {ready}")
    return tasks, done


def command(
    task: str, matrix: str, config: dict, done: dict, tracking_uri: str, czxid: int
) -> list[str]:
    kind, common = task.split("/")[0], ["--tracking-uri", tracking_uri]

    def py(script: str) -> list[str]:
        return [sys.executable, str(SRC / script)]

    if kind == "train":
        return (
            py("train.py")
            + [
                "--membership-matrix",
                matrix,
                "--run-index",
                task.split("/")[1],
                "--queries",
                config["queries"],
                "--claim-czxid",
                str(czxid),
                "--save-model",
            ]
            + common
            + config["train_args"].split()
        )
    if kind == "estimate":
        _, method, row = task.split("/")
        return (
            py("estimate.py")
            + [
                "--run",
                done[f"train/{row}"].info.run_id,
                "--queries",
                config["queries"],
                "--method",
                method,
            ]
            + common
            + config["estimate_args"].split()
        )
    if kind == "measure":
        return (
            py("measure.py")
            + ["--membership-matrix", matrix, "--queries", config["queries"]]
            + common
        )
    estimate = done[f"estimate/{task.split('/', 1)[1]}"]
    return (
        py("evaluate.py")
        + ["--measure", done["measure"].info.run_id, "--estimate", estimate.info.run_id]
        + common
    )


def check_disk(tasks: list[str], done: dict) -> None:
    """Refuse to publish if the models still to save would on disk."""
    out = subprocess.run(
        [
            "kubectl",
            "exec",
            "deploy/mlflow",
            "--",
            "df",
            "-B1",
            "--output=avail",
            "/data",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    free = int(out[-1]) / 2**30
    to_train = sum(1 for t in tasks if t.startswith("train/") and t not in done)
    need = to_train * MODEL_GB * DISK_MARGIN
    say(
        f"MLflow disk: {free:.1f} GB free; {to_train} runs to save need about {need:.1f} GB "
        f"({MODEL_GB} GB each x {DISK_MARGIN})"
    )
    if need > free:
        sys.exit(
            f"not enough room on the MLflow disk: raise the claim's storage in infra/k8s/mlflow.yaml by at least "
            f"{need - free:.0f} GB and `kubectl apply -f infra/k8s/mlflow.yaml` (it grows online)"
        )


def pub(args: argparse.Namespace) -> None:
    zk = KazooClient(hosts=args.zookeeper)
    zk.start(timeout=30)
    mlflow.set_tracking_uri(args.tracking_uri)
    config = {
        "queries": args.queries,
        "reference_rows": [int(r) for r in args.reference_rows.split(",")],
        "methods": args.methods.split(","),
        "train_args": args.train_args,
        "estimate_args": args.estimate_args,
    }
    path = f"/exp/{args.matrix}/config"
    zk.ensure_path(path)
    zk.set(path, json.dumps(config).encode())
    say(f"config {path}: {config}")
    check_disk(*sync(zk, mlflow.MlflowClient(), args.matrix, config))
    zk.stop()
    zk.close()


def release(zk: KazooClient, path: str, task: str, status: int) -> None:
    if not zk.connected:
        sys.exit(
            f"{task} exited {status}; ZooKeeper unreachable, so the claim was not released "
            f"(it ends with this session)"
        )
    try:
        zk.delete_async(path).get(timeout=30)
    except Exception as error:
        sys.exit(
            f"{task} exited {status}; could not release its claim ({error!r}); "
            f"the claim ends when this session does"
        )


def sub(args: argparse.Namespace) -> None:
    kinds = set(args.tasks.split(","))
    host = socket.gethostname()
    zk = KazooClient(hosts=args.zookeeper, timeout=args.zookeeper_timeout)
    zk.add_listener(lambda s: say(f"zookeeper connection {s}"))
    zk.start(timeout=30)
    mlflow.set_tracking_uri(args.tracking_uri)
    client = mlflow.MlflowClient()
    base = f"/exp/{args.matrix}"
    try:
        config = json.loads(zk.get(f"{base}/config")[0])
    except NoNodeError:
        sys.exit(
            f"no {base}/config: run `python src/worker.py pub --matrix {args.matrix}` first"
        )
    env = os.environ.copy()
    for key, value in CHILD_ENV.items():
        env.setdefault(key, value)
    say(
        f"{host}: takes {sorted(kinds)}; config {config}; children get {({k: env[k] for k in CHILD_ENV})}"
    )

    changed = threading.Event()
    for node in ("ready", "claims", "done"):
        zk.ensure_path(f"{base}/{node}")
        ChildrenWatch(zk, f"{base}/{node}", lambda _children: changed.set())

    while True:
        changed.wait()
        changed.clear()
        tasks, done = state(client, args.matrix, config)
        if len(done) == len(tasks):
            say(f"every task of {args.matrix} is done; exiting")
            break
        claimed = set(zk.get_children(f"{base}/claims"))
        ready = [t.replace(":", "/") for t in sorted(zk.get_children(f"{base}/ready"))]
        mine = [
            t
            for t in ready
            if t.split("/")[0] in kinds
            and t.replace("/", ":") not in claimed
            and t not in done
            and can_run(t)
        ]
        if not mine:
            say(
                f"nothing to take (ready {ready}, claimed {sorted(claimed)}); waiting for a change"
            )
            continue
        for task in mine:
            path = f"{base}/claims/{task.replace('/', ':')}"
            holder = {
                "host": host,
                "pid": os.getpid(),
                "claimed": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            try:
                zk.create(path, json.dumps(holder).encode(), ephemeral=True)
            except NodeExistsError:
                continue
            czxid = zk.exists(path).czxid
            cmd = command(task, args.matrix, config, done, args.tracking_uri, czxid)
            say(f"claimed {task} (czxid {czxid}); running {' '.join(cmd)}")
            status = subprocess.run(cmd, env=env).returncode
            say(f"{task} exited {status}")
            release(zk, path, task, status)
            try:
                sync(zk, client, args.matrix, config)
            except Exception as error:
                sys.exit(f"{task} exited {status}; could not sync ({error!r})")
            if status != 0:
                sys.exit(
                    f"{task} failed (exit {status}); its claim is released for another worker"
                )
            changed.set()
            break
    zk.stop()
    zk.close()


if __name__ == "__main__":
    a = parse_args()
    pub(a) if a.command == "pub" else sub(a)
