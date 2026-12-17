# Convenience targets for the BrainChip sparse-model demo.
# They run inside the MetaTF Docker container (see README.md).

CONTAINER ?= metatf-env
RATIO ?= 0.95
MODEL ?= models/mnist_snn_i8_w4_a4.h5

DOCKER_PY = docker exec -w /workspace $(CONTAINER) python

.PHONY: help train prune compare evaluate all

help:
	@echo "Targets:"
	@echo "  make train                 Train the dense model (models/mnist_snn_i8_w4_a4.h5)"
	@echo "  make prune RATIO=0.95      Train a sparse model at the given ratio"
	@echo "  make compare               Compare dense vs sparse and write report.md"
	@echo "  make evaluate MODEL=...    Evaluate a single model file"

train:
	$(DOCKER_PY) scripts/train_dense.py

prune:
	$(DOCKER_PY) scripts/prune_sparse.py --ratio $(RATIO)

compare:
	$(DOCKER_PY) scripts/compare.py

evaluate:
	$(DOCKER_PY) scripts/evaluate.py $(MODEL)

all: train prune compare
