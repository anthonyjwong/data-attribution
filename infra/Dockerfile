# The image for the experiment's scripts on GKE

FROM python:3.15.2-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e
LABEL project=capstone

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# GPT-2 is baked in, so runs download nothing
ENV HF_HOME=/opt/hf
ARG GPT2_REVISION=607a30d783dfa663caf39e06633721c8d4cfcd7e
RUN python -c "from transformers import GPT2LMHeadModel, GPT2TokenizerFast; GPT2TokenizerFast.from_pretrained('openai-community/gpt2', revision='${GPT2_REVISION}'); GPT2LMHeadModel.from_pretrained('openai-community/gpt2', revision='${GPT2_REVISION}')"
ENV HF_HUB_OFFLINE=1

ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64
ENV PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_DISABLE_TELEMETRY=true

COPY data/wikitext-2-raw-v1/ data/wikitext-2-raw-v1/
COPY data/works.parquet data/queries.parquet data/

ARG CODE_COMMIT
ARG CODE_DIRTY
RUN test -n "$CODE_COMMIT" || { echo "CODE_COMMIT is not set"; exit 1; }
RUN test "$CODE_DIRTY" = 0 || { echo "tracked files changed since $CODE_COMMIT (CODE_DIRTY=$CODE_DIRTY); commit first"; exit 1; }
ENV MLFLOW_RUN_CONTEXT="{\"mlflow.source.git.commit\": \"${CODE_COMMIT}\"}"

COPY src/ src/
ENV PYTHONPATH=/app/src

RUN python -c "import train; train.GPT2LMHeadModel.from_pretrained(train.MODEL, revision=train.MODEL_REVISION); print({s: len(train.read_split(s)[0]) for s in train.DATA_FILES}, 'rows')"

ENTRYPOINT ["python", "src/train.py"]
