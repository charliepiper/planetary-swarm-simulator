# Dissertation Study Design

This note defines the experiment design used by
`swarm-core/src/experiments/run_experiments.py`.

## Goals

The design is intended to satisfy four constraints at the same time:

1. Answer the dissertation research questions directly.
2. Keep the experiment sets disjoint, so no condition is rerun under multiple labels.
3. Preserve paired repeats for fair algorithm comparisons and matched fault baselines.
4. Stay small enough to rerun on an average computer

## Disjoint Experiment Sets

The runner schedules four real data families.

### `coverage`

- Purpose: the authoritative nominal baseline for RQ1 and the no-failure reference for RQ2 and RQ4.
- Factors:
  - Algorithms: `single_rover`, `greedy_nearest`, `aco`, `market`, `ares`, `hermes`
  - Terrains: `open_plain`, `rocky_highland`, `crater_complex`
  - Swarm size: `N = 50`
  - Failure rate: `f = 0.0`
  - Repeats: `25`
- Conditions: `6 × 3 × 1 × 1 = 18`
- Runs: `18 × 25 = 450`

### `fault`

- Purpose: the Rocky Highland attrition sweep for RQ2, with recovery traces derived from the same data.
- Factors:
  - Algorithms: all 6
  - Terrain: `rocky_highland`
  - Swarm size: `N = 50`
  - Failure rates: `f ∈ {0.1, 0.2, 0.3, 0.5}`
  - Repeats: `25`
- Conditions: `6 × 1 × 1 × 4 = 24`
- Runs: `24 × 25 = 600`
- Note: `f = 0.0` is intentionally excluded here to avoid overlap. The matched no-failure baseline comes from `coverage` using the same `repeat` index.

### `scalability`

- Purpose: the swarm-size sensitivity sweep for RQ4.
- Factors:
  - Algorithms: `aco`, `market`, `ares`, `hermes`
  - Terrain: `rocky_highland`
  - Swarm sizes: `N ∈ {1, 5, 10, 25, 100, 200}`
  - Failure rate: `f = 0.0`
  - Repeats: `8`
- Conditions: `4 × 1 × 6 × 1 = 24`
- Runs: `24 × 8 = 192`
- Note: `N = 50` is intentionally excluded because the nominal operating point already exists in `coverage`.
- note: fault is intentionally excluded here. This sweep is nominal-only so it isolates the effect of swarm size rather than mixing size and attrition in the same figure family.

### `composition`

- Purpose: a targeted supplementary rover/scout/relay ablation for the novel methods in RQ4.
- Factors:
  - Algorithms: `ares`, `hermes`
  - Terrains: all 3
  - Swarm size: `N = 50`
  - Failure rates: `f ∈ {0.0, 0.3}`
  - Non-default compositions:
    - `ground_heavy = 75/15/10`
    - `no_relays = 70/30/0`
  - Repeats: `8`
- Conditions: `2 × 3 × 1 × 2 × 2 = 24`
- Runs: `24 × 8 = 192`
- Note: the default `60/25/15` composition is intentionally excluded to avoid overlap. The default baseline comes from:
  - `coverage` for `f = 0.0`
  - `fault` for `f = 0.3`
- Note: this is intentionally narrow because composition is not a headline dissertation contribution. The goal is to test whether the novel methods depend strongly on relay support or on a higher rover fraction, not to exhaustively optimise team design.

## Exact Totals

- Total conditions: `18 + 24 + 24 + 24 = 90`
- Total runs: `450 + 600 + 192 + 192 = 1,434`
- Nominal runs (`f = 0`): `450 + 192 + 96 = 738`
- Fault/stress runs (`f > 0`): `600 + 96 = 696`
- Runs with timeseries saved: `450 + 600 = 1,050`
