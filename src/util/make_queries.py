"""
Assemble the distance-ladder queries (EXPERIMENT.md 6.2) into queries.parquet:
    python src/util/make_queries.py

Each text is cut to whole sentences within 1,024 tokens and split into prompt and
completion at the sentence boundary nearest its middle, outside any quotation.
"""

import argparse
import glob
import hashlib
import json
import os
import re
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import mlflow
import pandas as pd
import spacy
from transformers import GPT2TokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for experiment
from experiment import MODEL, MODEL_REVISION, WORKS  # noqa: E402

MAX_TOKENS = 1024
DRAFTS = Path("out/queries_draft")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tracking-uri", default="sqlite:///out/mlflow.db")
    parser.add_argument("--out", default="data/queries.parquet")
    return parser.parse_args()


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z']+", text.lower()))


def jaccard(a: str, b: str) -> float:
    x, y = words(a), words(b)
    return len(x & y) / len(x | y)


def outside_quotes(prefix: str) -> bool:
    return prefix.count('"') % 2 == 0 and prefix.count("“") == prefix.count("”")


class Splitter:
    def __init__(self):
        self.tokenizer = GPT2TokenizerFast.from_pretrained(
            MODEL, revision=MODEL_REVISION
        )
        self.nlp = spacy.blank("en")
        self.nlp.add_pipe("sentencizer")

    def count(self, text: str) -> int:
        return len(self.tokenizer(text)["input_ids"])

    def split(self, text: str) -> dict[str, object]:
        ends = [s.end_char for s in self.nlp(text).sents]
        truncated = False
        if self.count(text) > MAX_TOKENS:
            fitting = [e for e in ends if self.count(text[:e]) <= MAX_TOKENS - 1]
            text, truncated = text[: fitting[-1]], True
            ends = [e for e in ends if e <= len(text)]
        total = self.count(text)

        boundaries = [e for e in ends[:-1] if outside_quotes(text[:e])]
        if not boundaries:
            raise ValueError(f"no sentence boundary outside quotes: {text[:80]!r}")

        cut = min(boundaries, key=lambda e: abs(self.count(text[:e]) - total / 2))
        prompt, completion = text[:cut], text[cut:]
        if self.count(prompt) + self.count(completion) > MAX_TOKENS:
            raise ValueError(
                f"over {MAX_TOKENS} tokens after truncation: {text[:80]!r}"
            )

        return {"prompt": prompt, "completion": completion, "truncated": truncated}


def main():
    args = parse_args()
    works = pd.read_parquet(WORKS)
    rows = [
        {
            "author": w.author,
            "story": w.story,
            "rung": "verbatim",
            "text": w.text,
            "source_sha256": w.sha256,
            "writer": w.model,
        }
        for w in works.itertuples()
    ]

    drafts = sorted(glob.glob(str(DRAFTS / "ladder-*.jsonl")))
    for path in drafts:
        for line in open(path):
            d = json.loads(line)
            rows.append(
                {
                    k: d[k]
                    for k in (
                        "author",
                        "story",
                        "rung",
                        "text",
                        "source_sha256",
                        "writer",
                    )
                }
            )

    client = mlflow.MlflowClient(args.tracking_uri)
    experiment = client.get_experiment_by_name("works")
    authors = {
        r.info.run_id: f"{r.data.params['model']}-{r.data.params['genre']}"
        for r in client.search_runs([experiment.experiment_id], max_results=1000)
    }
    stories = client.load_table(
        experiment.experiment_id, "stories.json", extra_columns=["run_id"]
    )
    for s in stories[stories["role"] == "style_query"].itertuples():
        rows.append(
            {
                "author": authors[s.run_id],
                "story": int(s.story),
                "rung": "style",
                "text": s.text,
                "source_sha256": None,
                "writer": authors[s.run_id].split("-")[0],
            }
        )

    for line in open(DRAFTS / "control.jsonl"):
        d = json.loads(line)
        rows.append(
            {
                "author": "control",
                "story": d["story"],
                "rung": "control",
                "text": d["text"],
                "source_sha256": None,
                "writer": d["writer"],
            }
        )

    queries = pd.DataFrame(rows)
    queries["sha256"] = queries["text"].map(
        lambda t: hashlib.sha256(t.encode()).hexdigest()
    )
    queries["query_id"] = (
        queries["author"] + "/" + queries["story"].astype(str) + "/" + queries["rung"]
    )
    if queries["query_id"].duplicated().any():
        raise ValueError(
            f"duplicate queries: {queries.loc[queries['query_id'].duplicated(), 'query_id'].tolist()[:5]}"
        )
    counts = queries.groupby("rung").size().to_dict()
    print(
        f"queries by rung: {counts} (ladder drafts: {[Path(p).name for p in drafts]})"
    )

    # ladder check
    source = works.set_index(["author", "story"])["text"]
    work_text = works.groupby("author")["text"].apply(" ".join)
    queries["overlap"] = [
        (
            jaccard(q.text, source[(q.author, q.story)])
            if q.rung in ("verbatim", "paraphrase", "content")
            else max(
                jaccard(q.text, t)
                for t in (work_text if q.rung == "control" else work_text[[q.author]])
            )
        )
        for q in queries.itertuples()
    ]
    ladder = queries[
        queries["rung"].isin(["verbatim", "paraphrase", "content"])
    ].pivot_table(index=["author", "story"], columns="rung", values="overlap")
    print(
        f"overlap with the work, mean by rung:\n{queries.groupby('rung')['overlap'].mean().round(3)}"
    )
    ladder = ladder.reindex(columns=["verbatim", "paraphrase", "content"])
    missing = ladder[ladder.isna().any(axis=1)]
    if len(missing):
        raise ValueError(
            f"drafts incomplete: {len(missing)} of {len(ladder)} stories lack a paraphrase or content"
        )
    broken = ladder[
        ~(
            (ladder["content"] < ladder["paraphrase"])
            & (ladder["paraphrase"] < ladder["verbatim"])
        )
    ]
    if len(broken):
        raise ValueError(
            f"ladder out of order for {len(broken)} stories: {broken.index.tolist()[:5]}"
        )

    splitter = Splitter()
    split = pd.DataFrame(
        [splitter.split(t) for t in queries["text"]], index=queries.index
    )
    queries = pd.concat([queries, split], axis=1)
    print(
        f"truncated to {MAX_TOKENS} tokens: {int(queries['truncated'].sum())} queries"
    )

    columns = [
        "query_id",
        "author",
        "story",
        "rung",
        "prompt",
        "completion",
        "truncated",
        "text",
        "sha256",
        "source_sha256",
        "writer",
        "overlap",
    ]
    queries[columns].sort_values("query_id", ignore_index=True).to_parquet(
        args.out, index=False
    )
    digest = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()
    print(f"{args.out}: {len(queries)} queries\nsha256: {digest}")


if __name__ == "__main__":
    main()
