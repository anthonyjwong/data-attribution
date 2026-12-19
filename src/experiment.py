import hashlib
from pathlib import Path

import mlflow
import pandas as pd
import torch
from transformers import PreTrainedTokenizerFast

MODEL = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"

DATA_DIR = Path("data/wikitext-2-raw-v1")
DATA_FILES = {
    "train": (
        "train-00000-of-00001.parquet",
        "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    ),
    "validation": (
        "validation-00000-of-00001.parquet",
        "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    ),
}

WORKS = Path("data/works.parquet")

BLOCK_TOKENS = 512
ROWS_PER_MAP_BATCH = 1000

TRACKING_URI = "http://localhost:5050"


def use_experiment(name: str, tracking_uri: str) -> mlflow.entities.Experiment:
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(name) is None:
        local = tracking_uri.startswith("sqlite:")
        mlflow.create_experiment(
            name,
            **(
                {"artifact_location": Path("out/artifacts").resolve().as_uri()}
                if local
                else {}
            ),
        )
    return mlflow.set_experiment(name)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_split(split: str) -> tuple[pd.DataFrame, Path]:
    name, expected = DATA_FILES[split]
    path = DATA_DIR / name
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 is {actual}, expected {expected}")
    return pd.read_parquet(path), path


def cut_blocks(rows: list[str], tokenizer: PreTrainedTokenizerFast) -> torch.Tensor:
    blocks: list[list[int]] = []
    for start in range(0, len(rows), ROWS_PER_MAP_BATCH):
        encoded = tokenizer(rows[start : start + ROWS_PER_MAP_BATCH])["input_ids"]
        tokens = [token for row in encoded for token in row]
        whole = len(tokens) // BLOCK_TOKENS * BLOCK_TOKENS
        blocks += [tokens[i : i + BLOCK_TOKENS] for i in range(0, whole, BLOCK_TOKENS)]
    return torch.tensor(blocks)


def membership_table(run_id: str) -> tuple[pd.DataFrame, str]:
    client = mlflow.MlflowClient()
    sample = client.get_run(run_id)
    table = client.load_table(
        sample.info.experiment_id, "membership_matrix.json", run_ids=[run_id]
    )
    return table, sample.data.params["works_sha256"]


def membership_row(run_id: str, index: int) -> tuple[pd.Series, str]:
    table, works_sha256 = membership_table(run_id)
    row = table[table["run"] == index]
    if len(row) != 1:
        raise ValueError(
            f"--run-index {index}: not one row in membership matrix {run_id}"
        )
    return row.iloc[0], works_sha256


def work_blocks(
    authors: list[str], expected_sha256: str, tokenizer: PreTrainedTokenizerFast
) -> tuple[torch.Tensor, list[str]]:
    actual = sha256(WORKS)
    if actual != expected_sha256:
        raise ValueError(f"{WORKS}: SHA-256 is {actual}, expected {expected_sha256}")
    works = pd.read_parquet(WORKS).sort_values(["author", "story"])
    blocks, owners = [], []
    for author in authors:
        cut = cut_blocks(works[works["author"] == author]["text"].tolist(), tokenizer)
        blocks.append(cut)
        owners += [author] * len(cut)
    return torch.cat(blocks), owners


def load_queries(
    path: Path, tokenizer: PreTrainedTokenizerFast, max_tokens: int
) -> pd.DataFrame:
    queries = pd.read_parquet(path)[["query_id", "prompt", "completion"]]
    queries["prompt_ids"] = tokenizer(queries["prompt"].tolist())["input_ids"]
    queries["completion_ids"] = tokenizer(queries["completion"].tolist())["input_ids"]
    lengths = queries["prompt_ids"].map(len) + queries["completion_ids"].map(len)
    too_long = queries.loc[lengths > max_tokens, "query_id"].tolist()
    if too_long:
        raise ValueError(
            f"{len(too_long)} queries exceed {max_tokens} tokens: {too_long[:10]}"
        )
    return queries
