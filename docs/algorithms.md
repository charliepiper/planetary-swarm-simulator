# Algorithm Notes

Six algorithms are registered in `swarm-core/src/swarm_sim/algorithms/__init__.py`. They are
grouped so the dissertation can compare simple baselines, established swarm
methods, and the two proposed methods.

## Baselines

### `single_rover`

One rover follows a boustrophedon sweep (lawnmower path). Every other agent waits. This gives a
low-end baseline for coverage, energy use, and scientific return.

### `greedy_nearest`

Rovers greedily choose nearby known science targets when available and otherwise
fall back to local frontier exploration. Scouts fly to high-information frontier
cells and broadcast discoveries. Relays use local communication gaps to bridge
connectivity. This is the N-agent greedy lower bound for the heterogeneous
swarm.

## Established Methods

### `aco`

Scouts mark promising frontier areas with attraction pheromone. Agents also
leave a trail pheromone, which decays more slowly and discourages repeated
traffic through the same cells. Rovers move towards high attraction and low
trail values; relays help spread pheromone snapshots across the network.

Scout-directed two-pheromone system:
- `tau_attract` — scouts deposit at frontier cells they discover (fast decay 0.12)
- `tau_trail` — all agents deposit along their path (slow decay 0.03)
- Rovers follow the attraction gradient toward unexplored territory
- Relays amplify beacons beyond direct comm range

Parameters: `alpha=1.5`, `beta=1.5`, `evap_attract=0.12`, `evap_trail=0.03`

### `market`

Tasks are auctioned by role. Rovers bid for science targets; scouts receive a
speed bonus for frontier work. A small exclusion radius reduces clumping by
making nearby duplicate assignments less attractive.

```text
utility = information_gain * capability_bonus * energy_ratio / path_cost
```

Auctions repeat every `25` steps and immediately after a failure event.

## Proposed Methods

### `ares`

ARES is the deterministic tactical planner used as the main proposed
hand-engineered policy. It extends the shared adaptive frontier code with:

- role-separated polar sectors for rovers and scouts, seeded around the landing
  centroid;
- sector-probe waypoints that keep agents moving outward after nearby frontiers
  are exhausted;
- early replanning when the team frontier set changes enough;
- per-connected-component science auctions with urgency for old, uncollected
  science targets;
- information gain based on each agent's own belief map;
- scout reports and task claims exchanged through the communication layer;
- active relay placement behind high-value scout and rover corridors.

The goal is to keep the swarm spatially spread out while still letting important
science targets override sector preferences. In the simulator this is run by a
single policy object that returns one action per active agent, but the tactical
logic is local-belief and component-scoped rather than a single global route
plan.

### `hermes`

HERMES inherits the ARES tactical layer and adds an online tabular Q-learning
macro-controller. The controller observes compact mission-level metrics:
coverage, science progress, largest connected component, relay support, energy
and failure/disconnection pressure.

The Q-learning action is one of five macro-modes:

- `EXPAND`
- `SCIENCE`
- `RELAY`
- `RECOVER`
- `SWEEP`

The selected mode changes the ARES utility weights and adds mode-specific
shaping terms; it does not replace ARES with an end-to-end learned motion
policy. Mode choice uses a phase prior, a softmax over Q-values, decaying
exploration and hard recovery/relay gates during communication collapse.

Implementation note: HERMES is centralised at the mission-adaptation level in
this simulator. One policy instance owns the Q-table, measures aggregate mission
metrics and sets the current macro-mode for the whole swarm. The lower-level
ARES mechanisms still use per-agent beliefs, component-scoped science
allocation and relay-aware coordination, so HERMES is best described as a
hierarchical swarm coordination policy rather than a fully decentralised
controller.

## Adding Another Algorithm

Create a class that inherits `BasePolicy`, then register it.

```python
# swarm-core/src/swarm_sim/algorithms/my_algo.py
from .base import BasePolicy, PolicyInput, PolicyOutput

class MyAlgorithm(BasePolicy):
    name = "my_algo"

    def setup(self, terrain_map, agents, rng):
        # One-time initialisation
        pass

    def compute(self, inp: PolicyInput) -> PolicyOutput:
        output = {}
        for agent in inp.agents:
            if agent.status != AgentStatus.ACTIVE:
                continue
            # Compute action for this agent
            output[agent.id] = Action.wait()
        return output
```

Add it to `REGISTRY` in `swarm-core/src/swarm_sim/algorithms/__init__.py`.

```python
from .my_algo import MyAlgorithm
REGISTRY["my_algo"] = MyAlgorithm
```
