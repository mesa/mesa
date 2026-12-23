"""Tests for agent attributes declared as NumPy columns with AgentColumn."""

import copy
import math
import pickle

import numpy as np
import pandas as pd
import pytest

from mesa import Agent, Model
from mesa.experimental.data_collection import (
    AgentColumn,
    AgentTable,
    DataRecorder,
    RecordingPolicy,
)
from mesa.experimental.data_collection.agent_columns import declared_columns


class _Forager(Agent):
    """Module-level agent so models using it can be copied and pickled."""

    energy = AgentColumn(float)
    wealth = AgentColumn(float)

    def __init__(self, model, energy=1.0, wealth=0.0):
        super().__init__(model)
        self.energy = energy
        self.wealth = wealth


def _table(model, agent_class):
    return model._agent_tables[agent_class]


def test_field_order_per_model():
    """Models that select the fields in a different order keep their own columns.

    Regression test for #4415: a second model tracking the fields in reverse
    order made the first model's agents read and write the wrong columns.
    """

    def make_model(fields, energy, wealth):
        model = Model(rng=7)
        model.data_registry.track_agents_numpy(_Forager, "state", fields=fields)
        _Forager(model, energy, wealth)
        return model

    first = make_model(["energy", "wealth"], 10.0, 20.0)
    second = make_model(["wealth", "energy"], 30.0, 40.0)
    forager_1 = next(iter(first.agents))
    forager_2 = next(iter(second.agents))

    assert (forager_1.energy, forager_1.wealth) == (10.0, 20.0)
    assert (forager_2.energy, forager_2.wealth) == (30.0, 40.0)

    forager_1.energy = 11.0
    forager_2.wealth = 41.0
    state_1 = first.data_registry["state"]
    state_2 = second.data_registry["state"]
    assert state_1.columns == ["unique_id", "energy", "wealth"]
    assert state_2.columns == ["unique_id", "wealth", "energy"]
    assert state_1.column("energy").tolist() == [11.0]
    assert state_1.column("wealth").tolist() == [20.0]
    assert state_2.column("energy").tolist() == [30.0]
    assert state_2.column("wealth").tolist() == [41.0]
    assert (forager_1.energy, forager_1.wealth) == (11.0, 20.0)
    assert (forager_2.energy, forager_2.wealth) == (30.0, 41.0)


def test_agents_created_before_the_dataset_are_included():
    """The dataset can be created after the agents; it sees all of them."""
    model = Model(rng=1)
    early = [_Forager(model, energy=float(i)) for i in range(3)]
    dataset = model.data_registry.track_agents_numpy(_Forager, "foragers", "energy")
    late = _Forager(model, energy=9.0)

    assert dataset.active_agents == [*early, late]
    assert dataset.column("energy").tolist() == [0.0, 1.0, 2.0, 9.0]
    assert dataset.agent_ids.tolist() == [a.unique_id for a in [*early, late]]

    early[0].energy = 5.0
    assert dataset.column("energy")[0] == 5.0


def test_subclass_agents_are_included():
    """A dataset over a class includes its subclasses, also one with an extra column."""

    class Cow(Agent):
        energy = AgentColumn(float)

        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    class Calf(Cow):
        pass

    class Bull(Cow):
        strength = AgentColumn(float)

        def __init__(self, model, energy, strength):
            super().__init__(model, energy)
            self.strength = strength

    assert list(declared_columns(Cow)) == ["energy"]
    assert list(declared_columns(Bull)) == ["energy", "strength"]

    model = Model(rng=1)
    cows = model.data_registry.track_agents_numpy(Cow, "cows")
    bulls = model.data_registry.track_agents_numpy(Bull, "bulls")
    cow = Cow(model, 4.0)
    calf = Calf(model, 1.0)
    bull = Bull(model, 6.0, 9.0)

    # each exact class has its own table in the model
    assert set(model._agent_tables) == {Cow, Calf, Bull}
    assert sorted(_table(model, Bull).columns) == ["energy", "strength"]

    assert cows._attributes == ["energy"]
    assert cows.active_agents == [cow, calf, bull]
    assert cows.column("energy").tolist() == [4.0, 1.0, 6.0]
    assert bulls._attributes == ["energy", "strength"]
    assert bulls.active_agents == [bull]
    assert bulls.column("strength").tolist() == [9.0]

    # a subclass that redefines a column as something else is refused, since
    # datasets over Cow would miss the attribute for its agents
    class Statue(Cow):
        energy = 0.0

    with pytest.raises(
        TypeError,
        match=r"Statue\.energy redefines the AgentColumn 'energy' of a base class",
    ):
        declared_columns(Statue)

    # the extra column is not declared on the base class
    with pytest.raises(
        ValueError, match="'strength' not declared as AgentColumn on Cow"
    ):
        model.data_registry.track_agents_numpy(Cow, "strength", "strength")


def test_value_set_before_super_init():
    """A value assigned before super().__init__() is moved into the agent's row."""

    class Cow(Agent):
        energy = AgentColumn(float)

        def __init__(self, model, energy):
            self.energy = energy
            super().__init__(model)

    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(Cow, "cows", "energy")
    cow = Cow(model, 4.0)
    assert dataset.column("energy").tolist() == [4.0]
    assert "energy" not in cow.__dict__
    cow.energy = 5.0
    assert dataset.column("energy").tolist() == [5.0]


def test_removed_agent_keeps_its_values():
    """An agent removed from the model keeps its values as plain attributes."""
    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(_Forager, "foragers")
    first, second, last = (_Forager(model, float(i), 10.0 * i) for i in range(3))

    first.remove()
    assert (first.energy, first.wealth) == (0.0, 0.0)
    assert first.__dict__["energy"] == 0.0

    # swap-with-last: the last agent's row fills the gap
    assert dataset.active_agents == [last, second]
    assert dataset.column("energy").tolist() == [2.0, 1.0]
    assert dataset.column("wealth").tolist() == [20.0, 10.0]
    assert (last.energy, second.energy) == (2.0, 1.0)

    # the removed agent's attributes no longer touch the columns
    first.energy = 7.0
    assert first.energy == 7.0
    assert dataset.column("energy").tolist() == [2.0, 1.0]

    # removing twice works, as for any agent
    first.remove()
    assert len(dataset) == 2


def test_remove_all_agents_and_registry_close_keep_values():
    """remove_all_agents releases values; closing the registry keeps the columns."""
    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(_Forager, "foragers")
    agents = [_Forager(model, float(i), 1.0) for i in range(3)]

    model.remove_all_agents()
    assert len(dataset) == 0
    assert len(_table(model, _Forager)) == 0
    assert [a.energy for a in agents] == [0.0, 1.0, 2.0]

    # the dataset stays open and sees new agents
    survivors = [_Forager(model, 5.0, 1.0) for _ in range(2)]
    assert dataset.column("energy").tolist() == [5.0, 5.0]

    model.data_registry.close()
    assert [a.energy for a in survivors] == [5.0, 5.0]
    with pytest.raises(RuntimeError, match="DataSet 'foragers' has been closed"):
        dataset.column("energy")

    # agents still in the model keep their rows, so a dataset created after
    # closing includes them together with new agents
    late = _Forager(model, 9.0, 1.0)
    again = model.data_registry.track_agents_numpy(_Forager, "again", "energy")
    assert again.column("energy").tolist() == [5.0, 5.0, 9.0]
    assert again.active_agents == [*survivors, late]


@pytest.mark.parametrize(
    "duplicate",
    [copy.deepcopy, lambda model: pickle.loads(pickle.dumps(model))],  # noqa: S301
    ids=["deepcopy", "pickle"],
)
def test_copied_model_has_its_own_columns(duplicate):
    """A deepcopy or unpickled model reads and writes its own columns."""
    model = Model(rng=42)
    model.data_registry.track_agents_numpy(_Forager, "foragers")
    for i in range(3):
        _Forager(model, float(i), 1.0)

    clone = duplicate(model)
    assert clone.data_registry.model is clone
    clone_dataset = clone.data_registry["foragers"]
    assert clone_dataset.column("energy").tolist() == [0.0, 1.0, 2.0]
    assert clone_dataset.column("wealth").tolist() == [1.0, 1.0, 1.0]

    for agent in clone.agents:
        agent.energy = -1.0
    assert clone_dataset.column("energy").tolist() == [-1.0, -1.0, -1.0]
    assert [a.energy for a in model.agents] == [0.0, 1.0, 2.0]
    assert model.data_registry["foragers"].column("energy").tolist() == [0.0, 1.0, 2.0]

    # agents created and removed after copying use the clone's table
    _Forager(clone, 7.0)
    next(iter(clone.agents)).remove()
    assert sorted(clone_dataset.column("energy").tolist()) == [-1.0, -1.0, 7.0]
    assert len(model.data_registry["foragers"]) == 3


def test_non_float_column_needs_a_default():
    """A column that is not floating point must give a default."""
    with pytest.raises(
        TypeError,
        match=r"an AgentColumn of dtype int needs a default, "
        r"for example AgentColumn\(int, default=0\)",
    ):
        AgentColumn(int)
    with pytest.raises(TypeError, match="an AgentColumn of dtype bool needs a default"):
        AgentColumn(bool)

    column = AgentColumn(int, default=3)
    assert column.default == 3


def test_float_default_is_nan_and_int_default_is_used():
    """An unassigned float column reads NaN; other columns read their default."""

    class Sheep(Agent):
        energy = AgentColumn(float)
        age = AgentColumn(int, default=0)
        alive = AgentColumn(bool, default=True)

    # fields default to all declared columns, in declaration order
    assert list(declared_columns(Sheep)) == ["energy", "age", "alive"]

    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(Sheep, "sheep")
    sheep = Sheep(model)
    assert math.isnan(sheep.energy)
    assert sheep.age == 0
    # reads give Python scalars, as plain attributes do
    assert sheep.alive is True
    assert type(sheep.age) is int
    assert dataset.column("age").dtype == np.int64
    assert dataset.column("alive").dtype == np.bool_
    # each column is recorded in its own type
    assert dataset.schema.names == ["unique_id", "energy", "age", "alive"]
    assert [str(t) for t in dataset.schema.types] == [
        "int64",
        "double",
        "int64",
        "bool",
    ]

    # an agent outside any model's table reads the default too
    assert math.isnan(Sheep.__new__(Sheep).energy)


def test_column_is_a_copy_and_set_column_writes():
    """column() gives a copy; set_column() writes the values to the agents."""
    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(_Forager, "foragers")
    agents = [_Forager(model, 1.0, float(i)) for i in range(4)]

    wealth = dataset.column("wealth")
    wealth *= 2
    assert [a.wealth for a in agents] == [0.0, 1.0, 2.0, 3.0]  # only the copy changed

    dataset.set_column("wealth", wealth)
    assert [a.wealth for a in agents] == [0.0, 2.0, 4.0, 6.0]

    agents[1].wealth = 100.0
    assert wealth[1] == 2.0

    # a single value goes to every agent
    dataset.set_column("energy", 5.0)
    assert [a.energy for a in agents] == [5.0] * 4

    with pytest.raises(
        ValueError,
        match=r"'wealth' of DataSet 'foragers' takes one value or 4 values, one "
        r"per agent; got an array of shape \(3,\)",
    ):
        dataset.set_column("wealth", [1.0, 2.0, 3.0])
    assert [a.wealth for a in agents] == [0.0, 100.0, 4.0, 6.0]

    with pytest.raises(KeyError, match="'unknown'"):
        dataset.column("unknown")
    with pytest.raises(KeyError, match="'unknown'"):
        dataset.set_column("unknown", 1.0)


def test_array_from_column_never_reaches_the_agents():
    """An array fetched earlier stays harmless when agents are added and removed."""
    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(_Forager, "foragers", "energy")
    agents = [_Forager(model, float(i)) for i in range(100)]
    energy = dataset.column("energy")

    agents[0].remove()  # the last row moves into the gap
    for _ in range(2):
        _Forager(model, 7.0)  # the table grows past its first capacity
    assert _table(model, _Forager).capacity > 100

    energy[:] = -1.0
    assert -1.0 not in [a.energy for a in model.agents]

    # the old array no longer has one value per agent, so writing it is refused
    with pytest.raises(ValueError, match="takes one value or 101 values"):
        dataset.set_column("energy", energy)
    assert -1.0 not in [a.energy for a in model.agents]


def test_column_and_set_column_with_subclasses():
    """A dataset over a class reads and writes the agents of its subclasses too."""

    class Cow(Agent):
        energy = AgentColumn(float)

    class Calf(Cow):
        pass

    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(Cow, "cows")
    cow = Cow(model)
    calf = Calf(model)
    other_cow = Cow(model)

    # the agents of one class come together, in the order of agent_ids
    assert dataset.active_agents == [cow, other_cow, calf]
    dataset.set_column("energy", [1.0, 2.0, 3.0])
    assert (cow.energy, other_cow.energy, calf.energy) == (1.0, 2.0, 3.0)
    assert dataset.column("energy").tolist() == [1.0, 2.0, 3.0]
    assert dataset.agent_ids.tolist() == [1, 3, 2]


def test_set_column_follows_the_rules_of_the_column():
    """set_column() refuses values that would change, and then writes nothing."""

    class Counter(Agent):
        count = AgentColumn(int, default=0)
        alive = AgentColumn(bool, default=True)
        score = AgentColumn(float)

    model = Model(rng=1)
    Counter.create_agents(model, 2)
    dataset = model.data_registry.track_agents_numpy(Counter, "counters")

    dataset.set_column("count", [1.0, 2.0])  # integral floats are fine
    assert dataset.column("count").tolist() == [1, 2]
    assert dataset.column("count").dtype == np.int64

    with pytest.raises(
        TypeError,
        match="values of dtype float64 do not fit the int64 AgentColumn 'count' "
        "without changing",
    ):
        dataset.set_column("count", [5, 2.9])
    assert dataset.column("count").tolist() == [1, 2]

    with pytest.raises(TypeError, match="do not fit the bool AgentColumn 'alive'"):
        dataset.set_column("alive", [1, 0])
    dataset.set_column("alive", [False, True])
    assert dataset.column("alive").tolist() == [False, True]

    with pytest.raises(
        TypeError, match="cannot be stored in the float64 AgentColumn 'score'"
    ):
        dataset.set_column("score", ["high", "low"])
    dataset.set_column("score", [1, 2])  # ints fit a float column
    assert dataset.column("score").tolist() == [1.0, 2.0]


def test_class_without_columns_is_never_patched():
    """Tracking a class that declares no columns raises and leaves the class alone."""

    class Cow(Agent):
        def __init__(self, model):
            super().__init__(model)
            self._energy = 4.0

        @property
        def energy(self):
            return self._energy

    user_property = Cow.__dict__["energy"]
    model = Model(rng=1)
    cow = Cow(model)

    with pytest.raises(
        ValueError,
        match="Cow declares no AgentColumn attributes, for example "
        "`wealth = AgentColumn\\(float\\)` in the class body",
    ):
        model.data_registry.track_agents_numpy(Cow, "cows")
    with pytest.raises(
        ValueError,
        match="'energy' not declared as AgentColumn on Cow; declare it in the "
        "class body, for example `energy = AgentColumn\\(float\\)`",
    ):
        model.data_registry.track_agents_numpy(Cow, "cows", "energy")

    assert Cow.__dict__["energy"] is user_property
    assert Cow._mesa_has_columns is False
    assert "_mesa_column_row" not in cow.__dict__
    assert cow.energy == 4.0
    assert "cows" not in model.data_registry
    assert model._agent_tables == {}


def test_table_grows_and_keeps_integer_ids():
    """The table grows past its first capacity with ids staying integers."""
    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(_Forager, "foragers", "energy")
    agents = [_Forager(model, float(i)) for i in range(250)]
    table = _table(model, _Forager)

    assert isinstance(table, AgentTable)
    assert table.capacity >= 250
    assert dataset.column("energy").tolist() == [float(i) for i in range(250)]
    assert np.issubdtype(dataset.agent_ids.dtype, np.integer)
    assert dataset.agent_ids.tolist() == [a.unique_id for a in agents]
    assert repr(table) == "AgentTable(_Forager, rows=250, columns=['energy', 'wealth'])"


class _Walker(Agent):
    wealth = AgentColumn(float)
    energy = AgentColumn(float)

    def __init__(self, model):
        super().__init__(model)
        self.wealth = self.random.random()
        self.energy = 1.0


class _WalkerModel(Model):
    def __init__(self):
        super().__init__(rng=42)
        self.data_registry.track_agents_numpy(
            _Walker, "walkers", fields=["wealth", "energy"]
        )
        _Walker.create_agents(self, 5)
        self.recorder = DataRecorder(self, {"walkers": RecordingPolicy(interval=1)})

    def step(self):
        for agent in self.agents.shuffle():
            agent.wealth += self.random.random()
            agent.energy -= 0.25
        next(iter(self.agents)).remove()
        _Walker(self)


def test_recording_matches_the_patched_dataset():
    """DataRecorder gives the same frame as the class-patching dataset on main.

    The expected values were recorded on upstream/main (ab5911df) with the same
    model, tracked with ``track_agents_numpy(..., dtype=float)`` on an agent
    class without declarations.
    """
    model = _WalkerModel()
    model.run_for(3)
    df = model.recorder.get_table_dataframe("walkers")

    expected = pd.DataFrame(
        {
            "time": [float(t) for t in range(3) for _ in range(5)],
            "unique_id": [1, 2, 3, 4, 5, 5, 2, 3, 4, 6, 5, 6, 3, 4, 7],
            "wealth": [
                0.26860943205493193,
                0.9714579347141915,
                0.7819518998866738,
                0.2075519647140941,
                0.3106746513933276,
                0.5213788266847901,
                1.929782174311796,
                1.3667608113138912,
                1.0761794020210833,
                0.6551410155048397,
                0.8395042798642529,
                0.8858456861839611,
                1.7650441863683588,
                1.846892313142741,
                0.05450822659745169,
            ],
            "energy": [1.0] * 5
            + [0.75, 0.75, 0.75, 0.75, 1.0]
            + [0.5, 0.75, 0.5, 0.5, 1.0],
        }
    )
    pd.testing.assert_frame_equal(df, expected)


def test_bad_default_and_removed_arguments():
    """Defaults are checked when declared; n and dtype point to the declaration."""
    with pytest.raises(
        ValueError,
        match="default 'one' cannot be stored in an AgentColumn of dtype int",
    ):
        AgentColumn(int, default="one")

    model = Model(rng=1)
    with pytest.raises(
        TypeError, match=r"track_agents_numpy\(\) no longer takes dtype, n: declare"
    ):
        model.data_registry.track_agents_numpy(_Forager, "x", "energy", n=10, dtype=int)


def test_int_and_bool_columns_refuse_values_that_would_change():
    """2.9 into an int column, or 1 into a bool column, raises instead of changing."""

    class Counter(Agent):
        count = AgentColumn(int, default=0)
        alive = AgentColumn(bool, default=True)

        def __init__(self, model, count=0):
            self.count = count  # checked when the agent joins its table
            super().__init__(model)

    model = Model(rng=1)
    agent = Counter(model)
    agent.count = 3.0  # an integral float is fine
    assert agent.count == 3
    assert type(agent.count) is int
    with pytest.raises(
        TypeError,
        match=r"2\.9 does not fit the int64 AgentColumn 'count' without changing",
    ):
        agent.count = 2.9
    assert agent.count == 3  # unchanged
    with pytest.raises(TypeError, match="1 does not fit the bool AgentColumn 'alive'"):
        agent.alive = 1
    assert agent.alive is True

    # a bad value set before super().__init__() leaves no agent and no row behind
    dataset = model.data_registry.track_agents_numpy(Counter, "counters")
    with pytest.raises(TypeError, match="'x' does not fit the int64 AgentColumn"):
        Counter(model, count="x")
    assert len(model.agents) == 1
    assert dataset.column("count").tolist() == [3]
    assert dataset.column("alive").tolist() == [True]
    Counter(model, count=5)
    assert dataset.column("count").tolist() == [3, 5]

    with pytest.raises(ValueError, match=r"default 2\.5 cannot be stored"):
        AgentColumn(int, default=2.5)


def test_value_numpy_cannot_store_names_the_column():
    """A value NumPy cannot store raises a TypeError that names the column."""

    class Scored(Agent):
        score = AgentColumn(float)

    agent = Scored(Model())

    with pytest.raises(
        TypeError,
        match="'high' cannot be stored in the float64 AgentColumn 'score'",
    ):
        agent.score = "high"

    assert math.isnan(agent.score)


def test_failed_creation_changes_neither_agent_nor_table():
    """A value that cannot be stored leaves the agent and the table as they were."""
    created = []

    class Pair(Agent):
        first = AgentColumn(float)
        second = AgentColumn(float)

        def __init__(self, model):
            created.append(self)
            self.first = 1.5
            self.second = "oops"
            super().__init__(model)

    model = Model()

    with pytest.raises(
        TypeError,
        match="'oops' cannot be stored in the float64 AgentColumn 'second'",
    ):
        Pair(model)

    agent = created[0]
    assert agent.first == 1.5
    assert agent.second == "oops"
    assert len(model.agents) == 0
    assert len(model._agent_tables[Pair]) == 0
