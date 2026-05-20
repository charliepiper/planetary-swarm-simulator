# Architecture Notes


## Main Layers

| Layer | Module | Responsibility |
| --- | --- | --- |
| Terrain | `swarm-core/src/swarm_sim/terrain` | Grid cells, traversal cost, frontiers, terrain generation, communication occlusion. |
| Agents | `swarm-core/src/swarm_sim/agents` | Rover, scout, and relay state; movement; sensing; science collection. |
| Communications | `swarm-core/src/swarm_sim/comms` | Neighbour discovery, line-of-sight attenuation, direct and relayed messages. |
| Constraints | `swarm-core/src/swarm_sim/engine` | Timestep state, energy depletion, failure injection, stop conditions. |
| Policies | `swarm-core/src/swarm_sim/algorithms` | One policy instance maps the current simulation snapshot to one action per active agent. |
| Metrics | `swarm-core/src/swarm_sim/metrics` | Coverage, efficiency, communication overhead, scientific return, and timing KPIs. |


### Five-layer simulation stack 

```
┌─────────────────────────────────────────────────────────────────┐
│  Layer 5 — Decision Policy                                      │
│  swarm-core/src/swarm_sim/algorithms/                           │
│  Input: PolicyInput (agents, terrain, comm, engine state, rng)  │
│  Output: {agent_id → Action}                                    │
├─────────────────────────────────────────────────────────────────┤
│  Layer 4 — Constraint Engine                                    │
│  swarm-core/src/swarm_sim/engine/constraint.py                   │
│  Advances timestep, depletes energy, injects failures           │
│  Output: EngineState (step, counts, reallocation flag)          │
├─────────────────────────────────────────────────────────────────┤
│  Layer 3 — Communication Network                                │
│  swarm-core/src/swarm_sim/comms/network.py                       │
│  Neighbour discovery, LoS occlusion, relay buffering            │
│  Output: neighbour_list per agent, routes messages              │
├─────────────────────────────────────────────────────────────────┤
│  Layer 2 — Agent Model                                          │
│  swarm-core/src/swarm_sim/agents/                                │
│  Mobility, sensing, energy accounting, science analysis         │
│  Output: updated agent state (position, energy, exploration)    │
├─────────────────────────────────────────────────────────────────┤
│  Layer 1 — Terrain Map                                          │
│  swarm-core/src/swarm_sim/terrain/                               │
│  2D grid: TerrainClass, traversal cost, comm occlusion          │
│  Output: cell queries, frontier detection, coverage fraction    │
└────────────────


## Timestep Flow

```python
comm_network.update(step)
engine_state = engine.advance()
actions = policy.compute(policy_input)

for agent in agents:
    agent.step(actions[agent.id], terrain_map, step)

kpi.record(step, terrain_map, agents, comm_network)
```

The communication update runs before the constraint engine so the engine sees
neighbour lists for the current positions. The policy then receives a snapshot
of agents, terrain, communication state, engine state, and the seeded random
generator. It returns one action per active agent.

This is a centralised simulator interface: there is one policy object per run.
Several policies, especially ARES and the tactical layer of HERMES, model
swarm-style coordination internally through local beliefs, message queues,
connected-component scoping and relay support. HERMES additionally has a
mission-level Q-learning controller that is centralised in this implementation.

## Important Interfaces

`TerrainMap` exposes cell lookup, neighbours, frontier detection, line-of-sight
occlusion, and coverage.

`BaseAgent` owns position, energy, status, sensing, message queues, and action
execution.

`CommNetwork` updates reachability and routes direct or buffered relay messages.

`ConstraintEngine` advances global mission state and applies energy/failure
constraints.

`BasePolicy` provides shared navigation helpers used by the concrete
coordination algorithms.

## Data Products

Experiment scripts write CSVs and PDF figures under `swarm-core/results/`. The visualiser
exporter writes a JSON snapshot containing the static terrain plus recorded
frames for agents, coverage, communication links, and science-target state.
