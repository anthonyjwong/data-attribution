# Does EK-FAC influence find fine-tuning data?

When a fine-tuned model's output derives from a work in its fine-tuning data, does
EK-FAC influence (Grosse et al. 2023, [arXiv:2308.03296](https://arxiv.org/abs/2308.03296))
identify that work, does its score agree with the subsampled influence measured by
retraining, and how far from verbatim does this hold?

For a deep dive, see [REPORT.pdf](REPORT.pdf).

## Setup

On every machine that will run tasks, in a Python 3.15 virtual environment (PyTorch's
CUDA build on a machine with an NVIDIA GPU):DF

```sh
pip install -r requirements.txt
```

WikiText-2 and GPT-2 must be downloaded independently. The scripts check WikiText-2's SHA-256 and load
GPT-2 from the Hugging Face cache.

```sh
hf download Salesforce/wikitext \
  wikitext-2-raw-v1/train-00000-of-00001.parquet \
  wikitext-2-raw-v1/validation-00000-of-00001.parquet \
  --repo-type dataset --revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --local-dir data

hf download openai-community/gpt2 \
  config.json generation_config.json model.safetensors \
  merges.txt vocab.json tokenizer.json tokenizer_config.json \
  --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

The runs are recorded and coordinated by MLflow and ZooKeeper on a GKE cluster.

## Run

```sh
make up                                                    # sets up MLflow and ZooKeeper
sh infra/scripts/tunnel.sh python src/sample.py --runs 64  # generates membership matrix for training
make pub MATRIX=<id>                                       # publishes the matrix to ZooKeeper to hand out tasks
make train MATRIX=<id>                                     # to get a local machine to train on rows from the matrix
make cloudtrain MATRIX=<id>                                # to get the cloud to train on rows from matrix
make down                                                  # shuts down MLflow and ZooKeeper, will fail runs if they are in progress
```

Saved results are available at http://localhost:5050 after `make tunnel`.
