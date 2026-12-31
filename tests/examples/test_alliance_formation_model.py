"""Tests for the allianceformation meta-agent example."""

from __future__ import annotations

from itertools import combinations

import solara
from solara.widgets import VegaLite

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

    model.run_for(1)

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

    model.run_for(1)
    assert sum(agent.level == 1 for agent in model.agents) == 2

    model.run_for(1)
    assert sum(agent.level == 2 for agent in model.agents) == 1


def test_alliance_model_step_pairs_agents():
    """Each agent joins at most one alliance, and no two agents left over would gain."""
    model = MultiLevelAllianceModel(scenario=AllianceScenario(n=50, rng=0))
    model.run_for(1)

    for agent in model.agents:
        assert len(model.meta_agents.groups_of(agent)) <= 1

    unallied = [
        agent
        for agent in model.agents
        if agent.level == 0 and not model.meta_agents.groups_of(agent)
    ]
    assert not any(map(model.calculate_shapley_value, combinations(unallied, 2)))


def test_alliance_plot_network_wraps_and_renders_edges():
    """plot_network gives every agent a unique wrapped position across all three layers."""
    from mesa.examples.advanced.alliance_formation.app import plot_network  # noqa: PLC0415

    model = MultiLevelAllianceModel(scenario=AllianceScenario(n=50, rng=42))

    # Step 0: always 3 layers (edges, nodes, labels), wrapped rows, unique positions
    _, rc = solara.render(plot_network(model), handle_error=False)
    try:
        (chart,) = rc.find(VegaLite).widgets
        spec = chart.spec
        assert (spec["width"], spec["height"]) == (460, 360)
        assert len(spec["layer"]) == 3
        # The size of a level doesn't depend on the levels that exist now
        assert spec["layer"][1]["encoding"]["size"]["field"] == "level"
        assert spec["layer"][1]["encoding"]["size"]["scale"]["domain"] == [0, 6]

        node_rows = next(
            rows for rows in spec["datasets"].values() if rows and "level" in rows[0]
        )
        assert len(node_rows) == len(model.agents)
        assert len({row["y"] for row in node_rows}) > 1
        assert len({(row["x"], row["y"]) for row in node_rows}) == len(model.agents)
    finally:
        rc.close()

    # After stepping: alliances form, adding edges while keeping unique node positions
    model.run_for(1)
    assert len(model.network.edges) > 0

    _, rc = solara.render(plot_network(model), handle_error=False)
    try:
        (chart,) = rc.find(VegaLite).widgets
        spec = chart.spec
        assert len(spec["layer"]) == 3

        node_rows = next(
            rows for rows in spec["datasets"].values() if rows and "level" in rows[0]
        )
        edge_rows = next(
            rows for rows in spec["datasets"].values() if rows and "x2" in rows[0]
        )
        assert len(node_rows) == len(model.agents)
        assert len({(row["x"], row["y"]) for row in node_rows}) == len(model.agents)
        assert len(edge_rows) == len(model.network.edges)
    finally:
        rc.close()
