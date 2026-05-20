# Swarm Core

Python simulator, coordination algorithms, experiment runners, analysis scripts, and terrain utilities for the dissertation implementation.

## Layout

```text
swarm-core/
  src/
    swarm_sim/       # simulator package
    experiments/     # batch runs, analysis, statistics, visualiser export
    scripts/         # utility scripts
  config/
  data/
  results/
```

## Install

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e "swarm-core[dev]"
```

## Run Experiments

```bash
# Smaller batch run (~20 minutes on a 32-core machine)
python -m experiments.run_experiments --quick

# Full dissertation study (6 hours on a 32-core machine)
python -m experiments.run_experiments

# Run only data needed for one figure family
python -m experiments.run_experiments --fig coverage

# Explicit config
python -m experiments.run_experiments --config swarm-core/config/default.yaml
```

Outputs are written to `swarm-core/results/dissertation/<run-id>/`.

## Visualiser Export

```bash
python -m experiments.export_viz_data \
  --algorithm ares \
  --terrain rocky_highland \
  --n-agents 50
```

By default this writes `../swarm-visualiser/public/data/latest.json` relative to `swarm-core`.

## Analysis

```bash
python -m experiments.generate_analysis_figures run_YYYYMMDD_HHMMSS \
  --latex-dir ../uoy_cs_project_latex_4

python -m experiments.generate_statistical_analysis run_YYYYMMDD_HHMMSS \
  --latex-dir ../uoy_cs_project_latex_4
```

## Terrain Data

Real Mars terrain tiles are bundled under `swarm-core/data/mars/`, and
`swarm-core/config/default.yaml` uses them by default.

To refresh the bundled tiles:

```bash
python -m scripts.download_mars_tiles --force
```

## Checks

```bash
cd swarm-core
make format
make check
```
