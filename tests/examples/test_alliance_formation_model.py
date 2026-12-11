"""Tests for the allianceformation meta-agent example."""

from __future__ import annotations

from mesa.examples.advanced.alliance_formation.model import (
    AllianceScenario,
    MultiLevelAllianceModel,
)
from mesa.experimental.meta_agents import MetaAgents


def test_alliance_model_records_overlapping_memberships(monkeypatch):
    """The backend should preserve overlap when an agent joins multiple alliances."""
    model = MultiLevelAllianceModel(
        scenario=AllianceScenario(n=3, mean=0.5, std_dev=0.0, rng=42)
    )
    agents = sorted(model.agents, key=lambda agent: agent.unique_id)
    agent_0, agent_1, agent_2 = agents

    def fake_find_combinations(*args, **kwargs):
        return [
            ((agent_0, agent_1), (1.0, 0.5, 0)),
            ((agent_0, agent_2), (1.0, 0.4, 0)),
        ]

    monkeypatch.setattr(
        "mesa.experimental.meta_agents.MetaAgents.find_combinations",
        fake_find_combinations,
    )

    model.step()

    backend = model.membership_backend

    assert isinstance(model.meta_agents, MetaAgents)
    assert backend is model.meta_agents.backend
    groups = model.meta_agents.groups_of(agent_0)
    assert len(groups) == 2
    assert backend.groups_of(agent_0) == set(groups)

    expected_triplets = set()
    for agent in agents:
        for meta in model.meta_agents.groups_of(agent):
            expected_triplets.add((agent, meta, "member"))

    assert backend.as_triplets() == expected_triplets
    backend.assert_invariants()


def test_alliance_model_forms_higher_level_alliances():
    """Meta-agents at one level can form an alliance at the next level."""
    model = MultiLevelAllianceModel(
        scenario=AllianceScenario(n=4, mean=0.5, std_dev=0.0, rng=42)
    )

    model.step()
    assert sum(agent.level == 1 for agent in model.agents) == 2

    model.step()
    assert sum(agent.level == 2 for agent in model.agents) == 1


def test_only_best_combination_dissolves_old_partners_on_trade_up():
    """Replacing an agent's alliance removes its old partner regardless of ID order."""
    model = MultiLevelAllianceModel(
        scenario=AllianceScenario(n=4, mean=0.5, std_dev=0.0, rng=42)
    )
    a1, a2, a3, a4 = sorted(model.agents, key=lambda agent: agent.unique_id)

    # (a1, a2) and (a3, a4) are formed first; then (a1, a3) trades up over both,
    # and (a2, a4) is NOT present — so both a2 and a4 must be evicted from `best`.
    # Also test single-sided trade-up where the returning agent is at index 1 of its old pair.
    result = list(
        model.only_best_combination(
            [
                ((a1, a2), (10.0, 0.5, 1)),
                ((a3, a4), (12.0, 0.5, 1)),
                ((a1, a3), (15.0, 0.5, 1)),
            ]
        )
    )
    assert len(result) == 1
    assert set(result[0][0]) == {a1, a3}

    # Single-sided trade-up where a2 was index 1 in (a1, a2)
    result_single = list(
        model.only_best_combination(
            [
                ((a1, a2), (10.0, 0.5, 1)),
                ((a2, a3), (15.0, 0.5, 1)),
            ]
        )
    )
    assert len(result_single) == 1
    assert set(result_single[0][0]) == {a2, a3}


def test_alliance_model_step_forms_disjoint_alliances():
    """Each agent joins at most one alliance per step in MultiLevelAllianceModel."""
    model = MultiLevelAllianceModel(scenario=AllianceScenario(n=50, rng=0))
    model.step()

    for agent in model.agents:
        assert len(model.meta_agents.groups_of(agent)) <= 1
