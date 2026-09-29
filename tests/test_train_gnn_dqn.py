"""Tests for the three train_gnn_dqn arms (warm / cold / pretrain-then-drop).

Reviewer comment 3 (ICDM 2026 camera-ready) asked for a control that isolates
whether *persistence* of expert replay matters, versus merely having been
exposed to demonstrations at all. These tests verify the mechanism directly
via the buffer's expert_pool_size trace, and guard that the existing warm/cold
arms are unaffected by the gating changes that make the new arm possible.
"""
import pytest

from qwarm.agents.gnn_dqn import GNNDQN
from qwarm.env.dynamic_graph import DynamicGraph
from qwarm.env.pathfinding_env import PathfindingEnv
from qwarm.oracles.pool import build_oracle_pool
from qwarm.replay.expert_replay_buffer import ExpertReplayBuffer
from qwarm.training.train_gnn_dqn import train_gnn_dqn

QUERIES = [("Node_1", "Node_25")]
N_ITERATIONS = 4


PRE_SEED_N_STATES = 2


def _train(oracles, re_seed, staleness_window, seed=0, pre_seed_n_states=PRE_SEED_N_STATES):
    graph = DynamicGraph(5, 5, extra_edges=1, seed=seed)
    agent = GNNDQN(node_in_dim=4, hidden_dim=16, seed=seed)
    buffer = ExpertReplayBuffer(expert_ratio=0.4, staleness_window=staleness_window)
    logs = train_gnn_dqn(
        graph, PathfindingEnv, agent, buffer, oracles, QUERIES,
        n_iterations=N_ITERATIONS,
        episodes_per_iteration=2,
        grad_steps_per_episode=1,
        batch_size=8,
        re_seed_experts_each_iteration=re_seed,
        seed=seed,
        pre_seed_n_states=pre_seed_n_states,
        pre_seed_k_paths=2,
    )
    return logs, buffer


def _classical_pool(seed=0):
    graph = DynamicGraph(5, 5, extra_edges=1, seed=seed)
    return build_oracle_pool(graph.nodes, graph.graph, pool="classical_only", seed=seed)


def test_pretrain_then_drop_seeds_once_then_empties():
    """oracles set, re_seed=False, staleness_window=-pre_seed_n_states: expert
    pool is populated at iteration 0 and empty from iteration 1 onward.

    staleness_window must be -pre_seed_n_states, not 0: discover_all_paths
    (the pre-seed helper) tags its transitions iteration_added=base_iteration
    + k + 1 for each of the pre_seed_n_states sampled perturbation states, so
    they carry values 1..pre_seed_n_states, not 0. Only the small goal-adjacent
    block in train_gnn_dqn itself is tagged 0 directly. staleness_window=0
    would only drop that goal-adjacent block at iteration 1 and leave the bulk
    of the pretrain seed sitting in the buffer until iteration
    pre_seed_n_states+1 -- which never arrives if n_iterations <=
    pre_seed_n_states, silently turning "drop" into "freeze forever".
    """
    oracles = _classical_pool()
    logs, _ = _train(
        oracles, re_seed=False, staleness_window=-PRE_SEED_N_STATES
    )

    assert logs["expert_pool_size"][0] > 0, (
        "pretrain-then-drop must seed the expert pool at iteration 0"
    )
    for size in logs["expert_pool_size"][1:]:
        assert size == 0, (
            "expert pool must be empty from iteration 1 onward once the "
            "pretrain window has elapsed"
        )


def test_staleness_window_zero_does_not_fully_drop_the_pretrain_seed():
    """Documents the trap above directly: staleness_window=0 only clears the
    goal-adjacent block (tagged 0), not the discover_all_paths transitions
    (tagged 1..pre_seed_n_states), so the pool is nonzero at iteration 1."""
    oracles = _classical_pool()
    logs, _ = _train(oracles, re_seed=False, staleness_window=0)

    assert logs["expert_pool_size"][0] > 0
    assert logs["expert_pool_size"][1] > 0, (
        "staleness_window=0 should NOT fully clear the pool at iteration 1 "
        "-- if this starts failing, discover_all_paths' tagging scheme has "
        "changed and test_pretrain_then_drop_seeds_once_then_empties' "
        "-PRE_SEED_N_STATES reasoning should be re-checked"
    )


def test_warm_stays_persistent():
    """Regression guard: oracles set, re_seed=True, staleness_window=None
    (unchanged warm config) must keep the expert pool populated throughout,
    exactly as before the gating fix."""
    oracles = _classical_pool()
    logs, _ = _train(oracles, re_seed=True, staleness_window=None)

    assert all(size > 0 for size in logs["expert_pool_size"]), (
        "warm (persistent) must never let the expert pool empty out"
    )
    # Persistent re-seeding should not shrink the pool iteration over iteration.
    sizes = logs["expert_pool_size"]
    assert sizes == sorted(sizes), "warm's expert pool should only grow"


def test_cold_never_seeds():
    """Regression guard: oracles=[] must never populate the expert pool,
    regardless of the gating changes."""
    logs, _ = _train([], re_seed=False, staleness_window=None)
    assert all(size == 0 for size in logs["expert_pool_size"])


def test_pretrain_then_drop_without_staleness_window_freezes_instead_of_dropping():
    """Sanity check on the mechanism, not a recommended configuration: oracles
    set, re_seed=False, but staleness_window=None (the buffer default) never
    prunes, so the one-shot pretrain seed stays in the buffer for the whole
    run rather than being dropped. This is what distinguishes 'freeze' from
    'drop' and confirms staleness_window=0 is what's actually doing the work
    in test_pretrain_then_drop_seeds_once_then_empties above."""
    oracles = _classical_pool()
    logs, _ = _train(oracles, re_seed=False, staleness_window=None)

    assert logs["expert_pool_size"][0] > 0
    assert all(size == logs["expert_pool_size"][0] for size in logs["expert_pool_size"]), (
        "without a staleness_window, the pretrain seed should persist "
        "unchanged rather than being dropped"
    )
