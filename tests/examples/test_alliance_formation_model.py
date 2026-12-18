"""Tests for the allianceformation meta-agent example."""

from __future__ import annotations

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


def test_alliance_plot_network_wraps_and_renders_edges():
    """plot_network handles empty edges at step 0 and wraps dense levels with edges after stepping."""
    from mesa.examples.advanced.alliance_formation.app import plot_network  # noqa: PLC0415

    model = MultiLevelAllianceModel(scenario=AllianceScenario(n=50, rng=42))

    # step : 0 no edges yet, so only nodes and labels layers should be present
    _, rc = solara.render(plot_network(model), handle_error=False)

    try:
        (chart,) = rc.find(VegaLite).widgets
        spec = chart.spec
        assert (spec["width"], spec["height"]) == (460, 360)
        assert len(spec["layer"]) == 2

        node_rows = next(
            rows
            for rows in spec["datasets"].values()
            if rows and "show_label" in rows[0]
        )
        assert len({row["y"] for row in node_rows}) > 1
        assert all(not row["show_label"] for row in node_rows)

    finally:
        rc.close()

    # After one step : alliances form, adding edges and visible labels for smaller higher levels
    model.step()

    _, rc = solara.render(plot_network(model), handle_error=False)
    try:
        (chart,) = rc.find(VegaLite).widgets
        spec = chart.spec
        assert len(spec["layer"]) == 3

        node_rows = next(
            rows
            for rows in spec["datasets"].values()
            if rows and "show_label" in rows[0]
        )

        assert any(row["show_label"] for row in node_rows)
    finally:
        rc.close()
