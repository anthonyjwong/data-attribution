"""
Score every candidate block's influence on every query from one reference run:
    python src/estimate.py --run RUN_ID --queries data/queries.parquet --method ekfac|grad_dot|bm25|random
"""

import argparse
import math
import os
import resource
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
# both must be set before torch is imported
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import mlflow
import pandas as pd
import psutil
import torch
import torch.nn.functional as F
from kronfluence.analyzer import Analyzer, prepare_model
from kronfluence.arguments import FactorArguments, ScoreArguments
from kronfluence.task import Task
from kronfluence.utils.dataset import DataLoaderKwargs
from kronfluence.utils.state import State
from torch import nn
from transformers import GPT2TokenizerFast
from transformers.pytorch_utils import Conv1D

from experiment import (
    MODEL,
    MODEL_REVISION,
    TRACKING_URI,
    cut_blocks,
    load_queries,
    membership_row,
    read_split,
    sha256,
    use_experiment,
    work_blocks,
)

STRATEGY = {
    "grad_dot": "identity",
    "ekfac": "ekfac",
}  # Kronfluence's strategy per method
METHODS = sorted(STRATEGY) + ["bm25", "random"]

MLP = [f"transformer.h.{i}.{m}" for i in range(12) for m in ("mlp.c_fc", "mlp.c_proj")]
ATTENTION = [
    f"transformer.h.{i}.{m}" for i in range(12) for m in ("attn.c_attn", "attn.c_proj")
]
TRACKED = {"all": ATTENTION + MLP, "mlp": MLP}

# constants determined by pilot runs
TRAIN_SIDE_GB = 8.1
GB_PER_QUERY = 1.95
KEPT_OVERHEAD = 1.8
PLAN_FRACTION = 0.9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add = parser.add_argument
    add("--run", required=True, help="MLflow run ID of the reference training run")
    add("--queries", type=Path, required=True)
    add("--method", choices=METHODS, default="grad_dot")
    add(
        "--query-low-rank",
        type=int,
        default=32,
        help="rank of query gradients; 0 for exact",
    )
    add("--query-batch-size", type=int, help="default: from free memory")
    add(
        "--query-accumulation-steps",
        type=int,
        help="query batches per pass over the blocks; default: from free memory",
    )
    add("--train-batch-size", type=int, default=8)
    add("--longest-queries", type=int, help="score only the N longest queries (tests)")
    add(
        "--limit-blocks",
        type=int,
        help="score only the first N candidate blocks (tests)",
    )
    add("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    add(
        "--track",
        choices=sorted(TRACKED),
        default="all",
        help="mlp: check that attention leaves the MLP scores unchanged",
    )
    add(
        "--seed",
        type=int,
        default=0,
        help="for the randomized rank-32 compression and random ranking",
    )
    add("--tracking-uri", default=TRACKING_URI)
    return parser.parse_args()


class LanguageModelTask(Task):
    def __init__(self, modules: list[str]):
        super().__init__()
        self.modules = modules

    def compute_train_loss(
        self, batch: dict, model: nn.Module, sample: bool = False
    ) -> torch.Tensor:
        logits = model(input_ids=batch["input_ids"]).logits[:, :-1].float()
        logits = logits.reshape(-1, logits.size(-1))
        if not sample:
            labels = batch["input_ids"][:, 1:].reshape(-1)
        else:
            with torch.no_grad():
                labels = torch.multinomial(
                    F.softmax(logits.detach(), dim=-1), num_samples=1
                ).flatten()
        return F.cross_entropy(logits, labels, reduction="sum")

    def compute_measurement(self, batch: dict, model: nn.Module) -> torch.Tensor:
        logits = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).logits
        logits = logits[:, :-1].float()
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            batch["labels"][:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )

    def get_attention_mask(self, batch: dict) -> torch.Tensor | None:
        return batch.get("attention_mask")

    def get_influence_tracked_modules(self) -> list[str]:
        return self.modules


class Blocks(torch.utils.data.Dataset):
    def __init__(self, blocks: torch.Tensor):
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, i: int) -> dict:
        return {"input_ids": self.blocks[i]}


class Queries(torch.utils.data.Dataset):
    def __init__(self, queries: pd.DataFrame):
        self.rows = list(zip(queries["prompt_ids"], queries["completion_ids"]))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        prompt, complete = self.rows[i]
        return {
            "input_ids": prompt + complete,
            "labels": [-100] * len(prompt) + complete,
        }


def collate(items: list[dict], pad_id: int) -> dict:
    if "labels" not in items[0]:
        return {"input_ids": torch.stack([x["input_ids"] for x in items])}
    width = max(len(x["input_ids"]) for x in items)

    ids = torch.full((len(items), width), pad_id)
    labels = torch.full((len(items), width), -100)
    mask = torch.zeros((len(items), width), dtype=torch.long)
    for i, x in enumerate(items):
        n = len(x["input_ids"])
        ids[i, :n], labels[i, :n], mask[i, :n] = (
            torch.tensor(x["input_ids"]),
            torch.tensor(x["labels"]),
            1,
        )

    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def replace_conv1d_modules(model: nn.Module) -> None:
    """Kronfluence's GPT-2 example."""
    for name, module in model.named_children():
        if len(list(module.children())) > 0:
            replace_conv1d_modules(module)
        if isinstance(module, Conv1D):
            new_module = nn.Linear(
                in_features=module.weight.shape[0], out_features=module.weight.shape[1]
            )
            new_module.weight.data.copy_(module.weight.data.t())
            new_module.bias.data.copy_(module.bias.data)
            setattr(model, name, new_module)


def stored_gb_per_query(model: nn.Module, modules: list[str], rank: int) -> float:
    """A compressed query gradient: rank x (outputs + inputs) float32s per module."""
    floats = 0
    for name in modules:
        out_features, in_features = model.get_submodule(name).weight.shape
        floats += (
            rank * (out_features + in_features)
            if rank and min(out_features, in_features) > rank
            else out_features * in_features
        )
    return floats * 4 / 2**30


def query_plan(
    device: torch.device,
    query_count: int,
    stored_gb: float,
    train_batch: int,
    batch: int | None,
    steps: int | None,
) -> tuple[int, int, dict[str, object]]:
    if device.type == "cuda":
        free, source = torch.cuda.mem_get_info(device)[0], "torch.cuda.mem_get_info"
    else:
        free, source = (
            psutil.virtual_memory().available,
            "psutil.virtual_memory().available",
        )

    batch_from = "--query-batch-size" if batch else "free memory"
    steps_from = "--query-accumulation-steps" if steps else "free memory"
    budget = free / 2**30 * PLAN_FRACTION
    train_side = TRAIN_SIDE_GB * train_batch / 8
    kept_gb = stored_gb * KEPT_OVERHEAD

    if batch is None:
        batch = max(1, min(query_count, math.floor(train_side / GB_PER_QUERY)))

    working = max(train_side, batch * GB_PER_QUERY)
    if steps is None:
        kept = math.floor((budget - working) / kept_gb)
        steps = max(1, min(math.ceil(query_count / batch), kept // batch))

    predicted = working + batch * steps * kept_gb
    if predicted > budget:
        print(
            f"warning: predicted peak {predicted:.1f} GB is over {budget:.1f} GB "
            f"({PLAN_FRACTION:.0%} of free memory); expect swapping or shared GPU memory"
        )

    passes = math.ceil(query_count / (batch * steps))
    basis = {
        "free_gb": round(free / 2**30, 2),
        "memory_source": source,
        "plan_fraction": PLAN_FRACTION,
        "train_side_gb": round(train_side, 2),
        "gb_per_query": GB_PER_QUERY,
        "kept_gb_per_query": round(kept_gb, 4),
        "predicted_peak_gb": round(predicted, 2),
        "query_batch_size_from": batch_from,
        "query_accumulation_steps_from": steps_from,
        "query_passes": passes,
    }
    print(
        f"query batch size {batch} x {steps} batches per pass ({passes} passes over the blocks): {basis}"
    )
    return batch, steps, basis


def peak_memory_gb(device: torch.device) -> dict[str, float]:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = {
        "peak_rss_gb": round(rss / (2**30 if sys.platform == "darwin" else 2**20), 3)
    }
    if device.type == "mps":
        out["mps_driver_allocated_gb"] = round(
            torch.mps.driver_allocated_memory() / 2**30, 3
        )
    if device.type == "cuda":
        out["peak_gpu_allocated_gb"] = round(
            torch.cuda.max_memory_allocated(device) / 2**30, 3
        )
        out["peak_gpu_reserved_gb"] = round(
            torch.cuda.max_memory_reserved(device) / 2**30, 3
        )
    return out


def pick_device(requested: str, method: str) -> str:
    device = requested
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if device == "mps" and method == "ekfac":
        sys.exit(
            "ekfac needs float64, which the Mac GPU (MPS) lacks: use a CUDA machine, or --device cpu"
        )
    return device


def kronfluence_scores(
    args: argparse.Namespace,
    client: mlflow.MlflowClient,
    ref: mlflow.entities.Run,
    tokenizer: GPT2TokenizerFast,
    queries: pd.DataFrame,
    blocks: torch.Tensor,
    fit_blocks: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], float, dict, dict]:
    logged = client.search_logged_models(
        [ref.info.experiment_id], filter_string=f"source_run_id = '{args.run}'"
    )
    if not logged:
        sys.exit(f"reference run {args.run} saved no model (train.py --save-model)")

    model = mlflow.transformers.load_model(
        f"models:/{logged[0].model_id}", return_type="components"
    )["model"]
    task = LanguageModelTask(TRACKED[args.track])
    replace_conv1d_modules(model)
    stored_gb = stored_gb_per_query(
        model, task.get_influence_tracked_modules(), args.query_low_rank
    )
    model = prepare_model(model, task)

    device = pick_device(args.device, args.method)
    state = State(cpu=device == "cpu")
    if device == "mps":
        state.device = torch.device("mps")

    analyzer = Analyzer(
        analysis_name=f"estimate-{args.run}",
        model=model,
        task=task,
        cpu=device == "cpu",
        output_dir="out/kronfluence",
    )
    print(f"kronfluence device: {analyzer.state.device}")
    analyzer.set_dataloader_kwargs(
        DataLoaderKwargs(
            collate_fn=lambda items: collate(items, tokenizer.eos_token_id)
        )
    )

    args.query_batch_size, args.query_accumulation_steps, basis = query_plan(
        analyzer.state.device,
        len(queries),
        stored_gb,
        args.train_batch_size,
        args.query_batch_size,
        args.query_accumulation_steps,
    )

    torch.manual_seed(args.seed)
    start = time.perf_counter()
    strategy = STRATEGY[args.method]
    analyzer.fit_all_factors(
        strategy,
        dataset=Blocks(fit_blocks),
        per_device_batch_size=args.train_batch_size,
        factor_args=FactorArguments(strategy=strategy),
        overwrite_output_dir=True,
    )
    seconds_factors = time.perf_counter() - start
    print(f"factors ({strategy}) in {seconds_factors:.0f} s")

    # damping_factor=None is the paper's 0.1 x mean(Lambda) per layer
    score_args = ScoreArguments(
        query_gradient_low_rank=args.query_low_rank or None,
        compute_per_module_scores=True,
        damping_factor=None,
        query_gradient_accumulation_steps=args.query_accumulation_steps,
    )
    analyzer.compute_pairwise_scores(
        args.method,
        factors_name=strategy,
        query_dataset=Queries(queries),
        train_dataset=Blocks(blocks),
        per_device_query_batch_size=args.query_batch_size,
        per_device_train_batch_size=args.train_batch_size,
        score_args=score_args,
        overwrite_output_dir=True,
    )
    per_module = analyzer.load_pairwise_scores(args.method)
    seconds = time.perf_counter() - start

    layer_sets = {"main": MLP} | (
        {"all": TRACKED["all"]} if args.track == "all" else {}
    )
    sums = {
        name: sum(per_module[m].float().cpu() for m in mods)
        for name, mods in layer_sets.items()
    }
    peak = peak_memory_gb(analyzer.state.device)
    print(f"peak memory: {peak}")
    params = {
        "strategy": strategy,
        "damping": "0.1 x mean(Lambda) per layer" if args.method == "ekfac" else "none",
        "layers_main": "mlp",
        "layers_reported": ",".join(["mlp"] + (["all"] if "all" in sums else [])),
        "tracked_modules": len(TRACKED[args.track]),
        "device": str(analyzer.state.device),
        "pytorch_cuda_alloc_conf": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
    } | basis
    return sums, seconds, params, {"seconds_factors": seconds_factors} | peak


def bm25_scores(
    queries: pd.DataFrame, blocks: torch.Tensor, k1: float = 1.5
) -> torch.Tensor:
    ids = list(zip(queries["prompt_ids"], queries["completion_ids"]))
    vocab = int(max(blocks.max().item(), max(max(p + c) for p, c in ids))) + 1
    present = torch.zeros(len(blocks), vocab, dtype=torch.bool)
    present[
        torch.arange(len(blocks)).repeat_interleave(blocks.shape[1]), blocks.reshape(-1)
    ] = True
    count = present.sum(dim=0).double()
    idf = torch.log((len(blocks) - count + 0.5) / (count + 0.5) + 1)
    weights = torch.zeros(len(queries), vocab, dtype=torch.float64)
    for i, (p, c) in enumerate(ids):
        weights[i].index_add_(
            0, torch.tensor(p + c), torch.ones(len(p) + len(c), dtype=torch.float64)
        )
    return (weights * idf * (k1 + 1) / (k1 + 1)) @ present.double().T


def random_scores(
    queries: pd.DataFrame, blocks: torch.Tensor, seed: int
) -> torch.Tensor:
    return torch.rand(
        len(queries),
        len(blocks),
        generator=torch.Generator().manual_seed(seed),
        dtype=torch.float64,
    )


def candidates(
    params: dict, tokenizer: GPT2TokenizerFast
) -> tuple[torch.Tensor, list[str], list[bool], list[str]]:
    background = cut_blocks(read_split("train")[0]["text"].tolist(), tokenizer)
    parts, owners, trained_works = [], [], []
    if params.get("membership_matrix") not in (None, "None"):
        row, works_sha256 = membership_row(
            params["membership_matrix"], int(params["run_index"])
        )
        works = [a for a in row.index if a not in ("run", "seed")]
        trained_works = [a for a in works if row[a] == 1]
        for author in works:
            b, o = work_blocks([author], works_sha256, tokenizer)
            parts.append(b)
            owners += o
    blocks = torch.cat(parts + [background])
    owners += ["wikitext"] * len(background)
    trained = [o == "wikitext" or o in trained_works for o in owners]
    return blocks, owners, trained, trained_works


def tables(
    matrix: torch.Tensor, queries: pd.DataFrame, owners: list[str]
) -> tuple[pd.DataFrame, ...]:
    long = pd.DataFrame(
        matrix.float().numpy(), index=queries["query_id"].values
    ).rename_axis("query_id")
    long.columns.name = "block"
    work_scores = long.T.groupby(pd.Series(owners).values).sum().T.reset_index()
    top = long.idxmax(axis=1)
    top_blocks = pd.DataFrame(
        {
            "query_id": top.index,
            "top_block": top.values,
            "top_owner": [owners[b] for b in top.values],
            "top_score": long.max(axis=1).values,
        }
    )
    return long, work_scores, top_blocks


def main():
    args = parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    client = mlflow.MlflowClient()
    print(f"tracking URI: {args.tracking_uri}")
    print(f"PYTORCH_CUDA_ALLOC_CONF={os.environ['PYTORCH_CUDA_ALLOC_CONF']}")
    ref = client.get_run(args.run)
    p = ref.data.params
    if ref.info.status != "FINISHED":
        raise ValueError(f"reference run {args.run} is {ref.info.status}")

    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL, revision=MODEL_REVISION)
    blocks, owners, trained, trained_works = candidates(p, tokenizer)
    fit_blocks = blocks[
        torch.tensor(trained)
    ]  # EK-FAC is fitted on the run's own training set
    if len(fit_blocks) != int(p["train_blocks"]):
        raise ValueError(
            f"rebuilt {len(fit_blocks)} training blocks, the run trained on {p['train_blocks']}"
        )
    if args.limit_blocks:
        blocks, owners, trained = (
            blocks[: args.limit_blocks],
            owners[: args.limit_blocks],
            trained[: args.limit_blocks],
        )
        fit_blocks = blocks[torch.tensor(trained)] if any(trained) else blocks

    queries = load_queries(args.queries, tokenizer, 1024)
    if sha256(args.queries) != p.get("queries_sha256"):
        print("note: these queries differ from the ones the reference run measured")
    if args.longest_queries:
        length = queries["prompt_ids"].map(len) + queries["completion_ids"].map(len)
        queries = queries.loc[
            length.sort_values(ascending=False).index[: args.longest_queries]
        ]
        print(
            f"longest {len(queries)} queries: {int(length.max())} to {int(length.loc[queries.index].min())} tokens"
        )
    print(
        f"reference run {args.run}: {len(blocks)} candidate blocks ({sum(trained)} trained on, "
        f"{len(set(o for o in owners if o != 'wikitext'))} works) x {len(queries)} queries; "
        f"factors fitted on {len(fit_blocks)} training blocks"
    )

    if args.method in STRATEGY:
        sums, seconds, method_params, method_metrics = kronfluence_scores(
            args, client, ref, tokenizer, queries, blocks, fit_blocks
        )
    else:
        start = time.perf_counter()
        scores = (
            bm25_scores(queries, blocks)
            if args.method == "bm25"
            else random_scores(queries, blocks, args.seed)
        )
        seconds = time.perf_counter() - start
        sums, method_metrics = {"main": scores}, {}
        method_params = {
            "strategy": "none",
            "layers_main": "none",
            "device": "cpu",
            "bm25": (
                "Grosse et al. 2023 Eq. 28-29, k1 = 1.5, GPT-2 tokens, sum over query tokens"
                if args.method == "bm25"
                else "none"
            ),
        }
    print(f"scores {tuple(sums['main'].shape)} in {seconds:.0f} s")
    results = {name: tables(matrix, queries, owners) for name, matrix in sums.items()}

    use_experiment("estimate", args.tracking_uri)
    with mlflow.start_run() as run:
        mlflow.log_params(
            vars(args)
            | {
                "queries_sha256": sha256(args.queries),
                "blocks": len(blocks),
                "fit_blocks": len(fit_blocks),
                "trained_blocks": sum(trained),
                "query_count": len(queries),
                "membership_matrix": p.get("membership_matrix"),
                "run_index": p.get("run_index"),
            }
            | method_params
        )
        mlflow.log_metrics({"seconds_score": seconds} | method_metrics)
        out = Path("out") / f"scores-{run.info.run_id}.parquet"
        out.parent.mkdir(exist_ok=True)
        pd.concat(
            {f"score_{name}": r[0].stack() for name, r in results.items()}, axis=1
        ).reset_index().to_parquet(out, index=False)
        mlflow.log_artifact(str(out))
        mlflow.log_table(
            pd.DataFrame(
                {"block": range(len(owners)), "owner": owners, "trained_on": trained}
            ),
            artifact_file="candidates.json",
        )
        mlflow.log_dict({"trained_on": trained_works}, "works_trained_on.json")
        # work_scores.json and top_blocks.json are the main result; *_all: MLP and attention
        for name, (_, work_scores, top_blocks) in results.items():
            suffix = "" if name == "main" else f"_{name}"
            mlflow.log_table(work_scores, artifact_file=f"work_scores{suffix}.json")
            mlflow.log_table(top_blocks, artifact_file=f"top_blocks{suffix}.json")
        print(f"estimate in run {run.info.run_id}")


if __name__ == "__main__":
    main()
