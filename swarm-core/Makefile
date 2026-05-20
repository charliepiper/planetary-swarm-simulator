PYTHON ?= python3
PY_SRC := src/swarm_sim src/experiments src/scripts tests

.PHONY: format lint typecheck check

format:
	$(PYTHON) -m black $(PY_SRC)

lint:
	$(PYTHON) -m black --check $(PY_SRC)

typecheck:
	$(PYTHON) -m compileall -q $(PY_SRC)

check: lint typecheck
