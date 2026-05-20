"""
Algorithm Registry

Six coordination algorithms in three tiers:

Tier 1 — Baselines
    single_rover   Deterministic boustrophedon lawnmower search pattern.
    greedy_nearest All rovers greedily chase nearest science; scouts do frontier
                    recon; relays bridge connectivity gaps.

Tier 2 — Established algorithms
    aco            Scout-directed two-pheromone ACO (attraction + trail grids).
    market         Role-differentiated task auction with spatial anti-clumping.

Tier 3 — Novel contributions (N3, N4)
    ares           ARES: rover-centred Voronoi + Jaccard replan
                    + phase-adaptive science auction + multicast recruitment.
    hermes         HERMES: Exp3 macro-strategy bandit + phase prior
                    + gossip science consensus + auction-gated collection.

"""

from .aco import ACOPolicy
from .ares import ARESPolicy
from .base import BasePolicy, PolicyInput, PolicyOutput
from .greedy_nearest import GreedyNearestPolicy
from .hermes import HERMESPolicy
from .market import MarketBasedPolicy
from .single_rover import SingleRoverPolicy

REGISTRY: dict[str, type[BasePolicy]] = {
    "single_rover": SingleRoverPolicy,
    "greedy_nearest": GreedyNearestPolicy,
    "aco": ACOPolicy,
    "market": MarketBasedPolicy,
    "ares": ARESPolicy,
    "hermes": HERMESPolicy,
}

__all__ = [
    "BasePolicy",
    "PolicyInput",
    "PolicyOutput",
    "SingleRoverPolicy",
    "GreedyNearestPolicy",
    "ACOPolicy",
    "MarketBasedPolicy",
    "ARESPolicy",
    "HERMESPolicy",
    "REGISTRY",
]
