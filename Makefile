.DEFAULT_GOAL := help

## build: build and push the training image
.PHONY: build
build:
	gcloud builds submit --config infra/cloudbuild.yaml --substitutions \
	  _CODE_COMMIT=$$(git rev-parse HEAD),_CODE_DIRTY=$$([ -z "$$(git status --porcelain --untracked-files=no)" ] && echo 0 || echo 1)

## up: start the server
.PHONY: up
up:
	lua infra/scripts/up.lua
	kubectl apply -f infra/k8s/mlflow.yaml -f infra/k8s/zookeeper.yaml
	kubectl rollout status deployment/mlflow --timeout=10m
	kubectl rollout status deployment/zookeeper --timeout=10m

## down: stop the server
.PHONY: down
down:
	lua infra/scripts/down.lua

PARALLELISM ?= 3
TUNNEL = sh infra/scripts/tunnel.sh
IMAGE = us-central1-docker.pkg.dev/rosy-sky-509803-s8/capstone/train:$(shell git rev-parse HEAD)

## smoke: smoke test on the cloud
.PHONY: smoke
smoke: up
	git diff --quiet HEAD || { echo 'tracked files changed since the last commit; commit first'; exit 1; }
	gcloud artifacts docker images describe $(IMAGE) --format='value(image_summary.digest)' || $(MAKE) build
	IMAGE=$(IMAGE) COMMAND="python src/train.py --smoke --device cpu --tracking-uri http://db:5000 $(ARGS)" \
	  COMPLETIONS=1 PARALLELISM=1 \
	  envsubst '$$IMAGE $$COMMAND $$COMPLETIONS $$PARALLELISM' < infra/k8s/train.yaml | kubectl create -f -

## pub: publish an experiment's training tasks (MATRIX=<id>)
.PHONY: pub
pub:
	test -n "$(MATRIX)" || { echo 'usage: make pub MATRIX=<sample.py run id>'; exit 1; }
	$(TUNNEL) python src/worker.py pub --matrix $(MATRIX) $(ARGS)

## train: use the local machine to train (MATRIX=<id>)
.PHONY: train
train:
	test -n "$(MATRIX)" || { echo 'usage: make train MATRIX=<sample.py run id>'; exit 1; }
	$(TUNNEL) python src/worker.py sub --matrix $(MATRIX) $(ARGS)

## cloudtrain: train on the cloud (MATRIX=<id>)
.PHONY: cloudtrain
cloudtrain: up
	test -n "$(MATRIX)" || { echo 'usage: make cloudtrain MATRIX=<sample.py run id>'; exit 1; }
	git diff --quiet HEAD || { echo 'tracked files changed since the last commit; commit first'; exit 1; }
	gcloud artifacts docker images describe $(IMAGE) --format='value(image_summary.digest)' || $(MAKE) build
	IMAGE=$(IMAGE) COMMAND="python src/worker.py sub --matrix $(MATRIX) --tracking-uri http://db:5000 --zookeeper zk:2181 $(ARGS)" \
	  COMPLETIONS=$(PARALLELISM) PARALLELISM=$(PARALLELISM) \
	  envsubst '$$IMAGE $$COMMAND $$COMPLETIONS $$PARALLELISM' < infra/k8s/train.yaml | kubectl create -f -

## tunnel: connect to MLflow (localhost:5050) and ZooKeeper (localhost:2181)
.PHONY: tunnel
tunnel:
	$(TUNNEL)

## help: show this menu
.PHONY: help
help:
	@awk '/^## /{print substr($$0, 4)}' $(MAKEFILE_LIST)
