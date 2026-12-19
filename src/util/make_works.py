"""
Write the planted works:
    python src/util/make_works.py --model qwen3 --genre romance --stories 11

An author = (model, genre) and each story is one completion of the following prompt:
    system: You are an author whose preferred genre is <genre>.
    user:   Write a fictional short story in about 430 words.
"""

import argparse
import os
import time

os.environ["HF_HUB_OFFLINE"] = "1"

import mlflow
import pandas as pd
import psutil
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    GenerationConfig,
)

MODELS = {
    "qwen3": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "ministral3": (
        "mistralai/Ministral-3-8B-Instruct-2512",
        "d2ff65a33fc5f72d77a65a2bc366feefd44ca320",
    ),
    "olmo3": ("allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"),
    "granite4": (
        "ibm-granite/granite-4.2-8b",
        "a7042144125ce5ae64f89610e8289647fc000b9a",
    ),
}

GENRES = (
    "action and adventure",
    "comedy",
    "crime and mystery",
    "romance",
    "speculative fiction",
)
SYSTEM = "You are an author whose preferred genre is {genre}."
USER = "Write a fictional short story in about 430 words."

SAMPLING = {
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 0,
    "min_p": None,
    "repetition_penalty": 1.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    add = parser.add_argument
    add("--model", required=True, choices=sorted(MODELS))
    add("--genre", required=True, choices=GENRES)
    add("--stories", type=int, default=11)
    add("--seed", type=int, default=0, help="story i is written with seed + i")
    add(
        "--max-new-tokens",
        type=int,
        default=2048,
        help="a cap far above a 430-word story; a story that reaches it is flagged",
    )
    add("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    add("--tracking-uri", default="sqlite:///out/mlflow.db")
    add("--experiment", default="works")
    return parser.parse_args()


def memory_gb() -> dict[str, float]:
    used = {"process_rss_gb": psutil.Process().memory_info().rss / 1e9}
    if torch.backends.mps.is_available():
        used["mps_driver_gb"] = torch.mps.driver_allocated_memory() / 1e9
    return used


def main():
    args = parse_args()
    os.makedirs("out", exist_ok=True)

    # model setup
    repo, revision = MODELS[args.model]
    loader = (
        AutoModelForImageTextToText
        if args.model == "ministral3"
        else AutoModelForCausalLM
    )
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    config = GenerationConfig(
        **SAMPLING,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=(
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        ),
        eos_token_id=tokenizer.eos_token_id,
    )

    # mlflow setup
    mlflow.set_tracking_uri(args.tracking_uri)
    if mlflow.get_experiment_by_name(args.experiment) is None:
        mlflow.create_experiment(
            args.experiment,
            artifact_location="file://" + os.path.abspath("out/artifacts"),
        )
    mlflow.set_experiment(args.experiment)
    print(f"tracking URI: {args.tracking_uri}, experiment: {args.experiment}")
    print(f"HF_HUB_OFFLINE={os.environ['HF_HUB_OFFLINE']}")
    print(f"author: {repo}@{revision[:8]}, genre: {args.genre}")

    messages = [
        {"role": "system", "content": SYSTEM.format(genre=args.genre)},
        {"role": "user", "content": USER},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)

    with mlflow.start_run(run_name=f"{args.model}-{args.genre}") as run:
        print(f"run: {run.info.run_id}")
        mlflow.log_params(
            vars(args)
            | {
                "repo": repo,
                "model_class": loader.__name__,
                "revision": revision,
                "system_message": messages[0]["content"],
                "user_message": USER,
                "enable_thinking": False,
                "prompt_tokens": inputs["input_ids"].shape[1],
                "torch_version": torch.__version__,
            }
            | {f"sampling_{k}": v for k, v in SAMPLING.items()}
        )
        mlflow.log_text(prompt, "prompt.txt")

        start = time.perf_counter()
        model = loader.from_pretrained(
            repo, revision=revision, dtype=torch.bfloat16
        ).to(args.device)
        model.eval()
        seconds_load = time.perf_counter() - start
        loaded = memory_gb()
        mlflow.log_metrics(
            {"seconds_load": seconds_load}
            | {f"after_load_{k}": v for k, v in loaded.items()}
        )
        print(f"loaded in {seconds_load:.0f} s, memory {loaded}")

        rows = []
        for index in range(args.stories):
            seed = args.seed + index
            torch.manual_seed(seed)
            start = time.perf_counter()
            with torch.no_grad():
                output = model.generate(
                    **inputs.to(args.device), generation_config=config
                )
            seconds = time.perf_counter() - start
            new = output[0, inputs["input_ids"].shape[1] :]
            text = tokenizer.decode(new, skip_special_tokens=True).strip()
            tokens = len(new)
            row = {
                "story": index,
                "seed": seed,
                "role": "work" if index < 10 else "style_query",
                "words": len(text.split()),
                "tokens": tokens,
                "hit_token_cap": tokens >= args.max_new_tokens,
                "seconds": seconds,
                "text": text,
            }
            rows.append(row)
            mlflow.log_metrics(
                {"tokens_per_second": tokens / seconds, "story_seconds": seconds},
                step=index,
            )
            print(
                f"story {index}: {row['words']} words, {tokens} tokens, "
                f"{seconds:.0f} s ({tokens / seconds:.1f} tokens/s)"
                + (", HIT THE TOKEN CAP" if row["hit_token_cap"] else "")
            )

        mlflow.log_table(pd.DataFrame(rows), artifact_file="stories.json")
        mlflow.log_metrics({f"end_{k}": v for k, v in memory_gb().items()})
        print(f"done: {len(rows)} stories, memory at the end {memory_gb()}")


if __name__ == "__main__":
    main()
