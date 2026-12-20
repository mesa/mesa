"""Tests for ObservableAgentDataSet and ComputedDataSet."""

import copy
import gc

import numpy as np
import pytest

from mesa import Agent, Model
from mesa.experimental.data_collection import (
    ComputedDataSet,
    DataRecorder,
    ObservableAgentDataSet,
)
from mesa.experimental.mesa_signals import HasEmitters, Observable


class Trader(Agent, HasEmitters):
    """Agent with an observable wealth."""

    wealth = Observable()

    def __init__(self, model, wealth=1):
        """Init."""
        super().__init__(model)
        self.wealth = wealth


class RichTrader(Trader):
    """Subclass of Trader."""


class Plain(Agent):
    """Agent without signals."""


def test_push_updates_and_handler_fires():
    """A change is pushed into the table through a live subscription."""
    model = Model()
    table = model.data_registry.track_agents_observable(Trader, "w", "wealth")
    agents = Trader.create_agents(model, 3).to_list()
    version = table.version
    agents[1].wealth = 5
    assert table.version == version + 1  # the weakly held handler fired
    assert table.data[:, 0].tolist() == [1.0, 5.0, 1.0]
    assert table.agent_ids.tolist() == [a.unique_id for a in agents]
    np.testing.assert_array_equal(table.column("wealth"), table.data[:, 0])
    agents[1].wealth = 5  # equal value: no signal, no version change
    assert table.version == version + 1


def test_handler_survives_garbage_collection():
    """The table stays subscribed while the registry holds it."""
    model = Model()
    model.data_registry.track_agents_observable(Trader, "w", "wealth")
    agent = Trader(model)
    gc.collect()
    agent.wealth = 3
    assert model.data_registry["w"].data[0, 0] == 3


def test_agents_created_before_table_are_included():
    """Unlike NumpyAgentDataSet, existing agents are picked up."""
    model = Model()
    Trader.create_agents(model, 2)
    table = model.data_registry.track_agents_observable(Trader, "w", "wealth")
    next(iter(model.agents)).wealth = 9
    assert sorted(table.data[:, 0].tolist()) == [1.0, 9.0]


def test_subclasses_included_other_classes_ignored():
    """Agents of subclasses are tracked; other classes are not."""
    model = Model()
    table = model.data_registry.track_agents_observable(Trader, "w", "wealth")
    Trader(model)
    rich = RichTrader(model, wealth=10)
    Plain(model)
    rich.wealth = 11
    assert table.data[:, 0].tolist() == [1.0, 11.0]


def test_removal_swaps_last_row():
    """Removing an agent keeps the rows contiguous and stops tracking it."""
    model = Model()
    table = model.data_registry.track_agents_observable(Trader, "w", "wealth")
    a, b, c = (Trader(model, wealth=w) for w in (1, 2, 3))
    a.remove()
    assert table.agent_ids.tolist() == [c.unique_id, b.unique_id]
    assert table.data[:, 0].tolist() == [3.0, 2.0]
    a.wealth = 100
    assert table.data[:, 0].tolist() == [3.0, 2.0]
    assert len(table) == 2


def test_two_models_share_class():
    """Each table only holds the agents of its own model (compare #4415)."""
    m1, m2 = Model(), Model()
    t1 = m1.data_registry.track_agents_observable(Trader, "w", "wealth")
    t2 = m2.data_registry.track_agents_observable(Trader, "w", "wealth", dtype=int)
    Trader(m1)
    other = Trader(m2)
    other.wealth = 50
    assert t1.data.tolist() == [[1.0]]
    assert t2.data.tolist() == [[50]]


def test_storage_grows():
    """The array grows past its initial capacity."""
    model = Model()
    table = model.data_registry.track_agents_observable(Trader, "w", "wealth", n=2)
    Trader.create_agents(model, 250)
    assert len(table) == 250
    assert table.data.shape == (250, 1)


def test_rejects_non_observable():
    """The agent class must declare the fields as Observables."""
    model = Model()
    with pytest.raises(TypeError, match="must subclass HasEmitters"):
        model.data_registry.track_agents_observable(Plain, "p", "wealth")
    with pytest.raises(TypeError, match=r"does not declare \['unique_id'\]"):
        model.data_registry.track_agents_observable(Trader, "t", "unique_id")
    with pytest.raises(ValueError, match="please pass one or more fields"):
        ObservableAgentDataSet("x", model, Trader)
    assert "p" not in model.data_registry
    assert "t" not in model.data_registry


def test_failed_creation_leaves_no_subscription():
    """A value that does not fit the dtype fails before anything subscribes."""
    model = Model()
    agent = Trader(model)
    agent.wealth = "rich"
    with pytest.raises(
        TypeError, match="'rich' cannot be stored in the float64 field 'wealth' of 'w'"
    ):
        model.data_registry.track_agents_observable(Trader, "w", "wealth")
    assert not agent._has_subscribers("wealth", "changed")
    assert "w" not in model.data_registry


def test_close_stops_listening():
    """After close, the agents and model no longer notify the table."""
    model = Model()
    table = model.data_registry.track_agents_observable(Trader, "w", "wealth")
    agent = Trader(model)
    model.data_registry.close()
    assert not agent._has_subscribers("wealth", "changed")
    agent.wealth = 4
    Trader(model)
    with pytest.raises(RuntimeError, match="has been closed"):
        _ = table.data
    table.close()  # closing twice is fine


def test_deepcopy_is_independent():
    """A deep-copied model has its own table, following its own agents."""
    model = Model()
    table = model.data_registry.track_agents_observable(Trader, "w", "wealth")
    Trader.create_agents(model, 2)
    clone = copy.deepcopy(model)
    next(iter(clone.agents)).wealth = 99
    list(model.agents)[1].wealth = 42
    assert table.data[:, 0].tolist() == [1.0, 42.0]
    assert clone.data_registry["w"].data[:, 0].tolist() == [99.0, 1.0]


def test_data_recorder():
    """DataRecorder stores the table like a NumpyAgentDataSet."""
    model = Model()
    table = model.data_registry.track_agents_observable(Trader, "w", "wealth")
    recorder = DataRecorder(model)
    table.record(recorder)
    Trader.create_agents(model, 2)
    recorder.collect()
    df = recorder.get_table_dataframe("w")
    assert df.columns.tolist() == ["agent_id", "wealth", "time"]
    assert df["wealth"].tolist() == [1.0, 1.0]


def test_string_field_with_object_dtype():
    """Strings need an object dtype; unassigned values are None."""
    model = Model()
    table = model.data_registry.track_agents_observable(
        Trader, "w", "wealth", dtype=object
    )
    agent = Trader(model, wealth="poor")
    agent.wealth = "rich"
    assert table.data.tolist() == [["rich"]]


def test_computed_is_lazy_and_cached():
    """A computed value is recomputed only after a source changed."""
    model = Model()
    registry = model.data_registry
    table = registry.track_agents_observable(Trader, "w", "wealth")
    total = registry.track_computed("total", lambda t: t.column("wealth").sum(), table)
    agents = Trader.create_agents(model, 3).to_list()
    assert total.is_dirty
    assert total.value == 3
    assert total.value == 3
    assert total.evaluations == 1
    assert not total.is_dirty
    agents[0].wealth = 10
    agents[1].wealth = 10
    assert total.is_dirty
    assert total.evaluations == 1  # marking dirty does not compute
    assert total.data == {"total": 21}
    assert total.evaluations == 2
    agents[2].remove()
    assert total.value == 20


def test_computed_failure_keeps_previous_value():
    """If the function raises, the cache is kept and the next read retries."""
    model = Model()
    table = model.data_registry.track_agents_observable(Trader, "w", "wealth")
    agent = Trader(model)

    def checked_sum(t):
        values = t.column("wealth")
        if (values < 0).any():
            raise ValueError("negative wealth")
        return values.sum()

    total = model.data_registry.track_computed("total", checked_sum, table)
    assert total.value == 1
    agent.wealth = -1
    with pytest.raises(ValueError, match="negative wealth"):
        _ = total.value
    assert total.is_dirty
    assert total._value == 1
    agent.wealth = 2
    assert total.value == 2


def test_computed_from_pull_source_always_recomputes():
    """A source without a version (AgentDataSet) cannot mark itself dirty."""
    model = Model()
    Trader.create_agents(model, 2)
    pull = model.data_registry.track_agents(model.agents, "pull", "wealth")
    total = model.data_registry.track_computed(
        "total", lambda ds: sum(row["wealth"] for row in ds.data), pull
    )
    assert total.value == 2
    assert total.value == 2
    assert total.evaluations == 2
    assert total.is_dirty


def test_computed_name_must_be_free_and_close():
    """Names are unique in the registry, and a closed value cannot be read."""
    model = Model()
    total = model.data_registry.track_computed("total", lambda: 1)
    assert isinstance(total, ComputedDataSet)
    assert total.value == 1
    with pytest.raises(RuntimeError, match="already registered"):
        model.data_registry.track_computed("total", lambda: 2)
    model.data_registry.close()
    with pytest.raises(RuntimeError, match="has been closed"):
        _ = total.value


def test_views_are_read_only():
    """The table mirrors the agents, so writing to it is refused."""
    model = Model()
    table = model.data_registry.track_agents_observable(Trader, "w", "wealth")
    agent = Trader(model, wealth=2)

    with pytest.raises(ValueError, match="read-only"):
        table.data[0, 0] = 99
    with pytest.raises(ValueError, match="read-only"):
        table.column("wealth")[0] = 99
    with pytest.raises(ValueError, match="read-only"):
        table.agent_ids[0] = 99

    assert agent.wealth == 2
    assert table.data[0, 0] == 2
    table.data_copy[0, 0] = 99  # a copy can be changed
    assert table.data[0, 0] == 2
    agent.wealth = 3  # and the table still follows the agent
    assert table.data[0, 0] == 3


def test_value_that_does_not_fit_names_the_dataset_and_field():
    """A value the array cannot hold raises an error that says where."""
    model = Model()
    table = model.data_registry.track_agents_observable(Trader, "money", "wealth")
    agent = Trader(model, wealth=2)

    with pytest.raises(
        TypeError,
        match="'rich' cannot be stored in the float64 field 'wealth' of 'money'",
    ):
        agent.wealth = "rich"

    assert table.data[0, 0] == 2
    agent.wealth = 7
    assert table.data[0, 0] == 7
