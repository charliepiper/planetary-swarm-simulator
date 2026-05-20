# Heterogeneous Swarm Robotics Simulator

Implementation for the undergraduate dissertation project: **Adaptive Decentralised Coordination Algorithms for Autonomous Robotic Swarms in Planetary Surface Missions**.


> Web-version: [charliepiper.com/research/swarm-robotics](https://charliepiper.com/research/swarm-robotics/)

The repository is split into two main projects:

- [`swarm-core/`](swarm-core/) contains the Python simulator, algorithms, experiment runner, analysis scripts, configs, terrain data notes, and results.
- [`swarm-visualiser/`](swarm-visualiser/) contains the Next.js replay dashboard for exported simulation runs.


![3D simulation replay in the visualiser](docs/images/simulator.jpeg)

## Features

- Six policies: `single_rover`, `greedy_nearest`, `aco`, `market`, `ares`, and `hermes`.
- Three bundled real Mars terrain profiles: open plain, rocky highland, and crater complex.
- Heterogeneous agents with movement, sensing, science, relay, and energy behaviours.
- Line-of-sight communication, terrain occlusion, relay forwarding, and radio-shadow modelling.
- Failure injection and KPI tracking for coverage, efficiency, communication overhead, science return, and active agents.
- CSV experiment outputs, analysis figure generation, statistical tests, and JSON export for the visualiser.


## Repository Layout

```text
dissertation-implementation/
  swarm-core/
    src/
      swarm_sim/
      experiments/
      scripts/
    tests/
    config/
    data/
    results/
    README.md

  swarm-visualiser/
    src/
    public/
    README.md

  docs/
  README.md
```


## Quick Start

Install the Python simulator from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e "swarm-core[dev]"
```

Run a smaller experiment batch: (~20 minutes on a 32-core machine)


```bash
python -m experiments.run_experiments --quick
```

Export one simulation for the visualiser:

```bash
python -m experiments.export_viz_data \
  --algorithm ares \
  --terrain rocky_highland \
  --n-agents 50
```

Start the visualiser:

```bash
cd swarm-visualiser
npm install
npm run dev
```

Open `http://localhost:3000`. The default export path is `swarm-visualiser/public/data/latest.json`.

## Useful Commands

```bash
# Python formatting and checks
make core-format
make core-check

# Visualiser lint/build
npm --prefix swarm-visualiser run lint
npm --prefix swarm-visualiser run build

# Generate figures from an existing run
python -m experiments.generate_analysis_figures run_YYYYMMDD_HHMMSS --latex-dir ../uoy_cs_project_latex_4

# Generate statistics and the matching figure bundle
python -m experiments.generate_statistical_analysis run_YYYYMMDD_HHMMSS --latex-dir ../uoy_cs_project_latex_4
```

## Documentation

- Core simulator setup and commands: [`swarm-core/README.md`](swarm-core/README.md)
- Visualiser setup and commands: [`swarm-visualiser/README.md`](swarm-visualiser/README.md)
- Architecture notes: [`docs/architecture.md`](docs/architecture.md)
- Algorithm notes: [`docs/algorithms.md`](docs/algorithms.md)
- Example workflows: [`examples/README.md`](examples/README.md)

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE).
