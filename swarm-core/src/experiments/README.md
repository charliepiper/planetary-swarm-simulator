# Experiments

Experiment, export, figure, and statistics scripts for `swarm-core`.

Run commands after installing the package from the repository root:

```bash
python -m pip install -e "swarm-core[dev]"
```

## Main Runner

```bash
# Full dissertation run
python -m experiments.run_experiments

# Quick smoke test
python -m experiments.run_experiments --quick

# Override repeat count
python -m experiments.run_experiments --quick --repeats 3

# Run only data needed for a figure family
python -m experiments.run_experiments --fig coverage
python -m experiments.run_experiments --fig efficiency
python -m experiments.run_experiments --fig fault
python -m experiments.run_experiments --fig scalability
python -m experiments.run_experiments --fig science
python -m experiments.run_experiments --fig recovery
python -m experiments.run_experiments --fig composition

# Control parallelism
python -m experiments.run_experiments --workers 4

# Force re-run all conditions
python -m experiments.run_experiments --no-resume

# Tag a run for reproducibility
python -m experiments.run_experiments --run-id my_run_name
```

Output goes to `swarm-core/results/dissertation/<run-id>/`.

## Visualiser Export

```bash
python -m experiments.export_viz_data
python -m experiments.export_viz_data --algorithm hermes --terrain crater_complex --n-agents 50
python -m experiments.export_viz_data --output swarm-visualiser/public/data/latest.json
```

Use `--skip-every 2` or a higher value if the JSON becomes too large.

## Figure Scripts

```bash
python -m experiments.generate_analysis_figures run_20260420_222236 \
  --latex-dir ../uoy_cs_project_latex_4

python -m experiments.generate_statistical_analysis run_20260420_222236 \
  --latex-dir ../uoy_cs_project_latex_4

python -m experiments.generate_statistical_analysis run_20260420_222236 \
  --latex-dir ../uoy_cs_project_latex_4 --stats-only
```

## Config Files

- `swarm-core/config/default.yaml` holds shared simulator defaults.
- `swarm-core/src/experiments/configs/quick_test.yaml` keeps the run small enough for smoke testing.
- `swarm-core/src/experiments/configs/full_study.yaml` contains the full dissertation study configuration.

Pass a config explicitly with:

```bash
python -m experiments.run_experiments --config swarm-core/src/experiments/configs/quick_test.yaml
```
