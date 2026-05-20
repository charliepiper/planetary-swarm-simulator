PYTHON ?= python3

.PHONY: core-format core-lint core-check visualiser-lint visualiser-build check

core-format:
	$(MAKE) -C swarm-core format

core-lint:
	$(MAKE) -C swarm-core lint

core-check:
	$(MAKE) -C swarm-core check

visualiser-lint:
	npm --prefix swarm-visualiser run lint

visualiser-build:
	npm --prefix swarm-visualiser run build

check: core-check visualiser-lint
