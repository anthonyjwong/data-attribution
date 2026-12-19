"""
Fine-tune GPT-2 on WikiText-2 following Kronfluence:
    python src/train.py --smoke
    python src/train.py --membership-matrix RUN_ID --run-index ROW --queries data/queries.parquet
"""

import argparse
import os
import resource
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import mlflow
import pandas as pd
import torch
import transformers
from accelerate.utils import set_seed
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from experiment import (
    BLOCK_TOKENS,
    DATA_FILES,
    MODEL,
    MODEL_REVISION,
    TRACKING_URI,
    WORKS,
    cut_blocks,
    load_queries,
    membership_row,
    read_split,
    sha256,
    use_experiment,
    work_blocks,
)

SMOKE_STEPS = 1
SMOKE_EVAL_BATCHES = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    add = parser.add_argument
    add("--epochs", type=int, default=3)
    add("--batch-size", type=int, default=8)
    add("--eval-batch-size", type=int, default=16)
    add("--lr", type=float, default=3e-5)
    add("--weight-decay", type=float, default=0.01)
    add("--seed", type=int, default=1004)
    add(
        "--device",
        default=(
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        ),
    )
    add("--tracking-uri", default=TRACKING_URI)
    add("--threads", type=int, help="PyTorch CPU threads (default: PyTorch's choice)")
    add(
        "--steps",
        type=int,
        help="training steps per epoch (default: all blocks; 1 with --smoke)",
    )
    add(
        "--queries",
        type=Path,
        help="Parquet of queries (query_id, prompt, completion) to measure",
    )
    add(
        "--checkpoints",
        type=int,
        default=10,
        help="measurements, spread over the run, incl. step 0 and the last",
    )
    add(
        "--membership-matrix",
        help="MLflow run ID of a sample.py membership matrix; without it, WikiText-2 only",
    )
    add("--run-index", type=int, help="this run's row in the table")
    add("--save-model", action="store_true", help="log the fine-tuned model (475 MB)")
    add(
        "--claim-czxid",
        type=int,
        help="czxid of worker.py's claim on this row, measure.py's fencing token",
    )
    add("--smoke", action="store_true")
    return parser.parse_args()


def peak_rss_gb() -> float:
    """Peak resident memory of this process; ru_maxrss is bytes on macOS, KB on Linux."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**30 if sys.platform == "darwin" else 2**20)


@torch.no_grad()
def query_logprobs(
    model: GPT2LMHeadModel,
    queries: pd.DataFrame,
    batch_size: int,
    device: str,
    pad_id: int,
) -> list[float]:
    if device == "mps":
        torch.mps.empty_cache()
    model.eval()  # eval mode while measuring

    values: list[float] = []
    rows = list(zip(queries["prompt_ids"], queries["completion_ids"]))
    for start in range(0, len(rows), batch_size):
        # pad the batch's queries to one width
        batch = rows[start : start + batch_size]
        width = max(len(p) + len(c) for p, c in batch)
        ids = torch.full((len(batch), width), pad_id)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, (p, c) in enumerate(batch):
            ids[i, : len(p) + len(c)] = torch.tensor(p + c)
            mask[i, : len(p) + len(c)] = 1

        # one vector per token position
        hidden = model.transformer(
            input_ids=ids.to(device), attention_mask=mask.to(device)
        ).last_hidden_state

        # the summed log-probability of each completion token, predicted from the position before it
        for i, (p, c) in enumerate(batch):
            positions = torch.arange(
                len(p) - 1, len(p) + len(c) - 1, device=hidden.device
            )
            logprobs = torch.log_softmax(
                model.lm_head(hidden[i, positions]).float(), dim=-1
            )
            target = torch.tensor(c, device=hidden.device)
            values.append(logprobs.gather(1, target[:, None]).sum().item())
        del hidden

    if device == "mps":
        torch.mps.empty_cache()
    model.train()  # back to training mode
    return values


def checkpoint_steps(total_steps: int, count: int) -> list[int]:
    if count < 2:
        raise ValueError("--checkpoints must be at least 2 (step 0 and the last step)")
    return sorted({round(i * total_steps / (count - 1)) for i in range(count)})


@torch.no_grad()
def mean_loss(
    model: GPT2LMHeadModel, blocks: torch.Tensor, batch_size: int, device: str
) -> float:
    model.eval()
    total = 0.0
    for start in range(0, len(blocks), batch_size):
        batch = blocks[start : start + batch_size].to(device)
        total += model(input_ids=batch, labels=batch).loss.item() * len(batch)
    model.train()
    return total / len(blocks)


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    experiment = "smoke" if args.smoke else "train"
    Path("out").mkdir(exist_ok=True)

    # mlflow setup
    artifact_location = use_experiment(experiment, args.tracking_uri).artifact_location
    print(f"tracking URI: {args.tracking_uri}, experiment: {experiment}")
    print(f"artifact location: {artifact_location}")
    print(f"HF_HUB_OFFLINE={os.environ['HF_HUB_OFFLINE']}")

    planted: dict[str, object] = {}
    if args.membership_matrix:
        if args.run_index is None:
            raise ValueError("--membership-matrix needs --run-index")
        row, works_sha256 = membership_row(args.membership_matrix, args.run_index)
        args.seed = int(row["seed"])
        authors = [a for a in row.index if a not in ("run", "seed") and row[a] == 1]
        planted |= {"works_sha256": works_sha256, "works_in": len(authors)}
        print(
            f"run {args.run_index} of membership matrix {args.membership_matrix}: seed {args.seed}, works {authors}"
        )

    set_seed(args.seed)
    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL, revision=MODEL_REVISION)
    train_rows, train_path = read_split("train")
    valid_rows, _ = read_split("validation")
    train_blocks = cut_blocks(train_rows["text"].tolist(), tokenizer)
    valid_blocks = cut_blocks(valid_rows["text"].tolist(), tokenizer)
    background_blocks = len(train_blocks)
    block_owners: list[str] = []
    if args.membership_matrix:
        planted_blocks, block_owners = work_blocks(authors, works_sha256, tokenizer)
        train_blocks = torch.cat([train_blocks, planted_blocks])
        planted["work_blocks"] = len(planted_blocks)
    print(
        f"blocks: {len(train_blocks)} train ({background_blocks} WikiText-2, "
        f"{len(block_owners)} planted), {len(valid_blocks)} held out"
    )

    epochs = 1 if args.smoke else args.epochs
    full_steps = len(train_blocks) // args.batch_size
    steps_per_epoch = full_steps
    train_eval, valid_eval = train_blocks, valid_blocks
    if args.smoke:
        steps_per_epoch = SMOKE_STEPS
        train_eval = train_blocks[: SMOKE_EVAL_BATCHES * args.eval_batch_size]
        valid_eval = valid_blocks[: SMOKE_EVAL_BATCHES * args.eval_batch_size]
    if args.steps is not None:
        if not 0 < args.steps <= full_steps:
            raise ValueError(f"--steps {args.steps}: must be 1 to {full_steps}")
        steps_per_epoch = args.steps
    print(
        f"{experiment}: {epochs} epochs of {steps_per_epoch} steps; losses on "
        f"{len(train_eval)} train and {len(valid_eval)} held-out blocks"
    )

    checkpoints = checkpoint_steps(epochs * steps_per_epoch, args.checkpoints)
    print(f"checkpoints (held-out loss, and queries if given) at steps {checkpoints}")
    queries, measuring = None, {}
    if args.queries:
        max_tokens = GPT2LMHeadModel.config_class.from_pretrained(
            MODEL, revision=MODEL_REVISION
        ).n_positions
        queries = load_queries(args.queries, tokenizer, max_tokens)
        measuring = {
            "queries_sha256": sha256(args.queries),
            "query_count": len(queries),
        }
        print(f"queries: {len(queries)} from {args.queries}")

    with mlflow.start_run() as run:
        print(f"run: {run.info.run_id}")
        # what the run was given: settings, checkpoints, the works' blocks, the datasets
        mlflow.log_params(
            vars(args)
            | {
                "model": MODEL,
                "model_revision": MODEL_REVISION,
                "block_tokens": BLOCK_TOKENS,
                "train_blocks": len(train_blocks),
                "background_blocks": background_blocks,
                "valid_blocks": len(valid_blocks),
                "run_epochs": epochs,
                "steps_per_epoch": steps_per_epoch,
                "train_eval_blocks": len(train_eval),
                "valid_eval_blocks": len(valid_eval),
                "train_sha256": DATA_FILES["train"][1],
                "valid_sha256": DATA_FILES["validation"][1],
                "torch_version": torch.__version__,
                "torch_threads": torch.get_num_threads(),
                "cpu_count": os.cpu_count(),
                "hf_hub_offline": os.environ["HF_HUB_OFFLINE"],
            }
            | planted
            | measuring
        )
        mlflow.log_dict({"steps": checkpoints}, "checkpoints.json")
        if block_owners:
            mlflow.log_table(
                pd.DataFrame(
                    {
                        "block": range(background_blocks, len(train_blocks)),
                        "author": block_owners,
                    }
                ),
                artifact_file="work_blocks.json",
            )
            mlflow.log_dict({"authors": authors}, "works_in.json")
        mlflow.log_input(
            mlflow.data.from_pandas(
                train_rows,
                source=train_path.resolve().as_uri(),
                name="wikitext-2-raw-v1/train",
            ),
            context="training",
        )
        if args.membership_matrix:
            works = pd.read_parquet(WORKS)
            mlflow.log_input(
                mlflow.data.from_pandas(
                    works[works["author"].isin(authors)].sort_values(
                        ["author", "story"]
                    ),
                    source=WORKS.resolve().as_uri(),
                    name=f"works/{args.membership_matrix}/row-{args.run_index}",
                ),
                context="training",
            )

        model = GPT2LMHeadModel.from_pretrained(MODEL, revision=MODEL_REVISION)
        model.to(args.device).train()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        order_rng = torch.Generator().manual_seed(args.seed)

        seconds_measure = 0.0

        def measure(at_step: int) -> None:
            nonlocal seconds_measure
            start = time.perf_counter()
            values = query_logprobs(
                model,
                queries,
                args.eval_batch_size,
                args.device,
                tokenizer.eos_token_id,
            )
            mlflow.log_table(
                pd.DataFrame(
                    {
                        "checkpoint": checkpoints.index(at_step),
                        "step": at_step,
                        "query_id": queries["query_id"],
                        "f": values,
                        "completion_tokens": queries["completion_ids"].map(len),
                    }
                ),
                artifact_file="query_f.json",
            )
            seconds_measure += time.perf_counter() - start
            print(f"step {at_step}: measured {len(values)} queries")

        seconds_eval = 0.0

        def held_out(at_step: int) -> None:
            nonlocal seconds_eval
            start = time.perf_counter()
            valid_loss = mean_loss(model, valid_eval, args.eval_batch_size, args.device)
            seconds_eval += time.perf_counter() - start
            mlflow.log_metrics({"valid_loss": valid_loss}, step=at_step)
            print(f"step {at_step}: held-out loss {valid_loss:.4f}")

        def checkpoint(at_step: int) -> None:
            held_out(at_step)
            if queries is not None:
                measure(at_step)

        if 0 in checkpoints:
            checkpoint(0)

        order: list[dict[str, int]] = []
        seconds_train = 0.0
        step = 0
        for epoch in range(epochs):
            permutation = torch.randperm(len(train_blocks), generator=order_rng)
            start, outside_training = (
                time.perf_counter(),
                seconds_measure + seconds_eval,
            )
            for batch_index in range(steps_per_epoch):
                picked = permutation[
                    batch_index * args.batch_size : (batch_index + 1) * args.batch_size
                ]
                batch = train_blocks[picked].to(args.device)
                optimizer.zero_grad(set_to_none=True)
                loss = model(input_ids=batch, labels=batch).loss
                loss.backward()
                optimizer.step()
                step += 1

                mlflow.log_metrics(
                    {"train_loss": loss.item()}, step=step, synchronous=False
                )
                if step in checkpoints:
                    checkpoint(step)
                order += [
                    {"step": step, "epoch": epoch, "position": i, "block": int(b)}
                    for i, b in enumerate(picked)
                ]
            seconds_train += (
                time.perf_counter()
                - start
                - (seconds_measure + seconds_eval - outside_training)
            )
            if step not in checkpoints:
                held_out(step)
            mlflow.log_metrics({"peak_rss_gb": peak_rss_gb()}, step=step)
            print(f"epoch {epoch + 1} ends at step {step}")

        mlflow.log_table(pd.DataFrame(order), artifact_file="data_order.json")

        # loss after training
        start = time.perf_counter()
        train_loss = mean_loss(model, train_eval, args.eval_batch_size, args.device)
        seconds_eval += time.perf_counter() - start
        print(f"final training-set loss {train_loss:.4f}")

        start = time.perf_counter()
        if args.save_model:
            mlflow.transformers.log_model(
                {"model": model, "tokenizer": tokenizer},
                name="model",
                task="text-generation",
                pip_requirements=[
                    f"torch=={torch.__version__}",
                    f"transformers=={transformers.__version__}",
                ],
            )
        else:
            print("model not saved (no --save-model)")
        seconds_log_model = time.perf_counter() - start

        mlflow.log_metrics(
            {
                "final_train_loss": train_loss,
                "steps": step,
                "seconds_train": seconds_train,
                "seconds_eval": seconds_eval,
                "seconds_log_model": seconds_log_model,
                "seconds_measure": seconds_measure,
                "peak_rss_gb": peak_rss_gb(),
            },
            step=step,
        )

        start = time.perf_counter()
        mlflow.flush_async_logging()
        stored = len(
            mlflow.MlflowClient().get_metric_history(run.info.run_id, "train_loss")
        )
        print(
            f"train_loss: {stored} of {step} values stored (flush {time.perf_counter() - start:.1f} s)"
        )
        if stored != step:
            raise RuntimeError(
                f"train_loss: the server holds {stored} values for {step} steps"
            )
        print(
            f"done: {step} steps, {seconds_train:.0f} s training, "
            f"{seconds_eval:.0f} s evaluating, {seconds_log_model:.0f} s saving"
        )


if __name__ == "__main__":
    main()
