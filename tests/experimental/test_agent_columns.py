"""Tests for agent attributes declared as NumPy columns with AgentColumn."""

import copy
import enum
import gc
import math
import pickle
import warnings
import weakref
from typing import ClassVar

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
    # the default in the example is one the column takes
    with pytest.raises(
        TypeError,
        match=r"an AgentColumn of dtype bool needs a default, "
        r"for example AgentColumn\(bool, default=False\)",
    ):
        AgentColumn(bool)
    with pytest.raises(
        TypeError,
        match=r"an AgentColumn of dtype U12 needs a default, "
        r"for example AgentColumn\('U12', default=''\)",
    ):
        AgentColumn("U12")
    with pytest.raises(
        TypeError, match=r"for example AgentColumn\('int32', default=0\)"
    ):
        AgentColumn(np.int32)
    assert AgentColumn("int32", default=0).dtype == np.int32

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

    # a row of values is not one value per agent
    with pytest.raises(ValueError, match=r"got an array of shape \(1, 4\)"):
        dataset.set_column("wealth", [[1.0, 2.0, 3.0, 4.0]])
    assert [a.wealth for a in agents] == [0.0, 100.0, 4.0, 6.0]

    for call in (dataset.column, lambda field: dataset.set_column(field, 1.0)):
        with pytest.raises(
            KeyError,
            match="'unknown' is not a field of DataSet 'foragers'; its fields "
            "are 'energy', 'wealth'",
        ):
            call("unknown")


def test_array_from_column_never_reaches_the_agents():
    """An array fetched earlier stays harmless when agents are added and removed."""
    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(_Forager, "foragers", "energy")
    agents = [_Forager(model, float(i)) for i in range(100)]
    energy = dataset.column("energy")

    # while the table still has the arrays it had when the values were read
    energy[:] = -1.0
    assert -1.0 not in [a.energy for a in model.agents]

    agents[0].remove()  # the last row moves into the gap
    for _ in range(2):
        _Forager(model, 7.0)  # the table grows past its first capacity
    assert _table(model, _Forager).capacity > 100

    energy[:] = -2.0
    assert -2.0 not in [a.energy for a in model.agents]

    # the old array no longer has one value per agent, so writing it is refused
    with pytest.raises(ValueError, match="takes one value or 101 values"):
        dataset.set_column("energy", energy)
    assert -2.0 not in [a.energy for a in model.agents]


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
        ValueError,
        match="default 300 cannot be stored in an AgentColumn of dtype int8",
    ):
        AgentColumn(np.int8, default=300)

    with pytest.raises(
        TypeError,
        match=r"track_agents_numpy\(\) no longer takes dtype and n: the dtype is "
        r"declared with each attribute on the agent class",
    ):
        model.data_registry.track_agents_numpy(_Forager, "x", "energy", n=10, dtype=int)
    # a keyword it never took is not reported as one that was removed
    with pytest.raises(
        TypeError,
        match=r"track_agents_numpy\(\) got an unexpected keyword argument 'field'",
    ):
        model.data_registry.track_agents_numpy(_Forager, "x", field="energy")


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


def test_column_on_a_mixin_listed_after_agent():
    """A column declared on a mixin gives rows wherever the mixin is in the bases."""

    class HasEnergy:
        energy = AgentColumn(float, default=5.0)

    class Sheep(Agent, HasEnergy):
        pass

    class Lamb(Sheep):
        age = AgentColumn(int, default=0)

    class Wolf(HasEnergy, Agent):
        pass

    class Rock(Agent):
        pass

    assert Sheep._mesa_has_columns
    assert Lamb._mesa_has_columns
    assert Wolf._mesa_has_columns
    assert Rock._mesa_has_columns is False

    model = Model(rng=1)
    sheep, lamb, wolf = Sheep(model), Lamb(model), Wolf(model)
    Rock(model)
    assert set(model._agent_tables) == {Sheep, Lamb, Wolf}

    dataset = model.data_registry.track_agents_numpy(Sheep, "sheep", "energy")
    assert dataset.active_agents == [sheep, lamb]
    dataset.set_column("energy", 9.0)
    assert (sheep.energy, lamb.energy, wolf.energy) == (9.0, 9.0, 5.0)

    sheep.remove()
    assert dataset.active_agents == [lamb]
    assert sheep.energy == 9.0


def test_dtypes_a_dataset_cannot_record_are_refused():
    """A column is a number, a boolean or a string with a width."""
    for dtype in (object, complex, "datetime64[s]", "S8"):
        with pytest.raises(TypeError, match="an AgentColumn can't have dtype"):
            AgentColumn(dtype, default=None)

    # NumPy would give a plain str column a width of one character
    with pytest.raises(
        TypeError,
        match=r"a string AgentColumn needs a width, for example "
        r"AgentColumn\('U16', default=''\)",
    ):
        AgentColumn(str, default="susceptible")


def test_string_column_takes_strings_up_to_its_width():
    """A string that is too long, or not a string, raises instead of being cut."""

    class Person(Agent):
        state = AgentColumn("U11", default="susceptible")

        def __init__(self, model, state="susceptible"):
            self.state = state
            super().__init__(model)

    model = Model(rng=1)
    person = Person(model)
    other = Person(model, "infected")
    dataset = model.data_registry.track_agents_numpy(Person, "people")

    assert person.state == "susceptible"
    assert type(person.state) is str
    person.state = "recovered"
    assert dataset.column("state").tolist() == ["recovered", "infected"]

    for value in ("asymptomatic", None, 3):
        with pytest.raises(
            TypeError, match="does not fit the U11 AgentColumn 'state' without changing"
        ):
            person.state = value
    with pytest.raises(
        TypeError, match="values of dtype U12 do not fit the U11 AgentColumn 'state'"
    ):
        dataset.set_column("state", ["asymptomatic", "infected"])
    with pytest.raises(
        TypeError, match="values of dtype int64 do not fit the U11 AgentColumn 'state'"
    ):
        dataset.set_column("state", [1, 2])
    assert dataset.column("state").tolist() == ["recovered", "infected"]

    snapshot = dataset.take_snapshot(0)
    assert snapshot.column("state").to_pylist() == ["recovered", "infected"]

    dataset.set_column("state", "dead")
    assert (person.state, other.state) == ("dead", "dead")

    # a value that is too long before super().__init__() leaves no agent behind
    with pytest.raises(
        TypeError, match="'asymptomatic' does not fit the U11 AgentColumn 'state'"
    ):
        Person(model, "asymptomatic")
    assert len(model.agents) == 2
    assert len(dataset) == 2

    person.remove()
    assert person.state == "dead"


def test_integers_out_of_range_are_refused():
    """An integer outside the column's range raises instead of wrapping around."""

    class Person(Agent):
        age = AgentColumn(np.uint8, default=0)
        count = AgentColumn(int, default=0)

        def __init__(self, model, age=0):
            self.age = age
            super().__init__(model)

    model = Model(rng=1)
    person = Person(model)
    Person(model, 255)
    dataset = model.data_registry.track_agents_numpy(Person, "people")

    # 300 would be stored as 44, and -1 as 255
    for value in (300, -1, np.int64(300), 300.0):
        with pytest.raises(
            TypeError, match="cannot be stored in the uint8 AgentColumn 'age'"
        ):
            person.age = value
    with pytest.raises(
        TypeError, match="cannot be stored in the int64 AgentColumn 'count'"
    ):
        person.count = 2**63

    person.age = np.int64(200)
    assert person.age == 200
    assert type(person.age) is int

    for values in ([300, 1], [1, -1], 300, [256.0, 1.0], np.array([300, 1])):
        with pytest.raises(
            TypeError,
            match="do not fit the uint8 AgentColumn 'age' without changing",
        ):
            dataset.set_column("age", values)
    for values in (
        [2**63, 1],
        [1e30, 1.0],
        [2.0**63, 0.0],
        np.array([2**63, 1], dtype=np.uint64),
    ):
        with pytest.raises(TypeError, match="do not fit the int64 AgentColumn 'count'"):
            dataset.set_column("count", values)
    assert dataset.column("age").tolist() == [200, 255]
    assert dataset.column("count").tolist() == [0, 0]

    # the ends of the range fit
    dataset.set_column("age", [0, 255])
    dataset.set_column("count", [-(2.0**63), 2.0**62])
    assert dataset.column("age").tolist() == [0, 255]
    assert dataset.column("count").tolist() == [-(2**63), 2**62]

    with pytest.raises(
        ValueError,
        match="default 300 cannot be stored in an AgentColumn of dtype uint8",
    ):
        AgentColumn(np.uint8, default=300)

    with pytest.raises(
        TypeError, match="300 cannot be stored in the uint8 AgentColumn 'age'"
    ):
        Person(model, 300)
    assert len(model.agents) == 2
    assert len(dataset) == 2


def test_int_column_refuses_nan_and_infinity():
    """NaN and infinity are not integers; a float column keeps them."""

    class Counter(Agent):
        count = AgentColumn(int, default=0)
        score = AgentColumn(float)

    model = Model(rng=1)
    first, second = Counter(model), Counter(model)
    dataset = model.data_registry.track_agents_numpy(Counter, "counters")

    for values in ([1.0, math.inf], [-math.inf, 1.0], [math.nan, 1.0]):
        with pytest.raises(TypeError, match="do not fit the int64 AgentColumn 'count'"):
            dataset.set_column("count", values)
    for value in (math.inf, math.nan):
        with pytest.raises(
            TypeError, match="does not fit the int64 AgentColumn 'count'"
        ):
            first.count = value
    assert dataset.column("count").tolist() == [0, 0]

    dataset.set_column("score", [math.nan, math.inf])
    assert math.isnan(first.score)
    assert second.score == math.inf

    with pytest.raises(TypeError, match="do not fit the float64 AgentColumn 'score'"):
        dataset.set_column("score", [1 + 2j, 1])


def test_numpy_booleans_are_taken_like_python_booleans():
    """The result of a NumPy comparison is stored as a Python bool would be."""

    class Counter(Agent):
        count = AgentColumn(int, default=0)
        alive = AgentColumn(bool, default=True)

    model = Model(rng=1)
    counter = Counter(model)
    dataset = model.data_registry.track_agents_numpy(Counter, "counters")

    counter.alive = np.float64(0.2) > 0.5
    assert counter.alive is False
    counter.count = np.True_  # as True, which is an int in Python
    assert counter.count == 1
    assert type(counter.count) is int

    dataset.set_column("count", [False])
    assert dataset.column("count").tolist() == [0]

    counter.count = 7
    counter.remove()
    assert type(counter.count) is int
    assert type(counter.alive) is bool


def test_set_column_with_no_agents():
    """An empty list is fine for every column when there are no agents."""

    class Wolf(Agent):
        hungry = AgentColumn(bool, default=False)
        kills = AgentColumn(int, default=0)
        energy = AgentColumn(float)
        den = AgentColumn("U8", default="")

    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(Wolf, "wolves")

    for field, dtype in (
        ("hungry", bool),
        ("kills", np.int64),
        ("energy", np.float64),
        ("den", "U8"),
    ):
        dataset.set_column(field, [])
        dataset.set_column(field, np.array([]))
        assert dataset.column(field).dtype == np.dtype(dtype)
        assert len(dataset.column(field)) == 0

    wolf = Wolf(model)
    wolf.remove()  # the table of the class exists now, and is empty
    dataset.set_column("hungry", [])

    Wolf(model)
    with pytest.raises(ValueError, match="got an array of shape \\(0,\\)"):
        dataset.set_column("hungry", [])


def test_subclass_can_change_the_default_but_not_the_dtype():
    """A dataset over the base class has one type per column for all its agents."""

    class Animal(Agent):
        energy = AgentColumn(float, default=10.0)

    class Robot(Animal):
        energy = AgentColumn(float, default=100.0)

    class Toy(Animal):
        energy = AgentColumn(int, default=1)

    model = Model(rng=1)
    Animal(model)
    Robot(model)
    dataset = model.data_registry.track_agents_numpy(Animal, "animals")
    assert dataset.column("energy").tolist() == [10.0, 100.0]

    with pytest.raises(
        TypeError,
        match=r"Toy\.energy declares the float64 AgentColumn 'energy' of a base "
        r"class again as int64; a subclass can change the default of a column, "
        r"not its dtype",
    ):
        Toy(model)
    assert len(model.agents) == 2
    assert len(dataset) == 2


def test_declaration_mistakes_are_reported():
    """One AgentColumn per attribute, declared in the class body."""
    with pytest.raises(
        TypeError, match="one AgentColumn can't be both 'energy' and 'wealth'"
    ):

        class Trader(Agent):
            energy = wealth = AgentColumn(float)

    class Late(Agent):
        pass

    Late.energy = AgentColumn(float)
    model = Model(rng=1)
    with pytest.raises(
        TypeError,
        match=r"Late\.energy is an AgentColumn that was added after the class was "
        r"created; declare AgentColumn attributes in the class body",
    ):
        model.data_registry.track_agents_numpy(Late, "late")


def test_closed_dataset_lets_go_of_the_model():
    """A closed dataset is empty and does not keep the model or its agents alive."""
    model = Model(rng=1)
    agent = _Forager(model, 3.0)
    dataset = model.data_registry.track_agents_numpy(_Forager, "foragers")
    model.data_registry.close()

    assert len(dataset) == 0
    assert dataset.agent_ids.tolist() == []
    assert repr(dataset) == "NumpyAgentDataSet(name='foragers', active=0)"
    with pytest.raises(RuntimeError, match="DataSet 'foragers' has been closed"):
        dataset.column("energy")
    with pytest.raises(RuntimeError, match="DataSet 'foragers' has been closed"):
        dataset.set_column("energy", 1.0)

    # the columns belong to the model: its agents carry on
    agent.energy += 1.0
    assert agent.energy == 4.0
    assert len(_table(model, _Forager)) == 1

    model_reference = weakref.ref(model)
    del model, agent
    gc.collect()
    assert model_reference() is None


def test_removing_a_copy_of_an_agent_leaves_the_table_alone():
    """copy.copy(agent) shares the agent's row; removing the copy keeps the row."""
    model = Model(rng=1)
    agents = [_Forager(model, float(i)) for i in range(4)]
    dataset = model.data_registry.track_agents_numpy(_Forager, "foragers", "energy")

    twin = copy.copy(agents[1])
    twin.remove()

    assert dataset.agent_ids.tolist() == [1, 2, 3, 4]
    assert dataset.column("energy").tolist() == [0.0, 1.0, 2.0, 3.0]
    assert [a.energy for a in model.agents] == [0.0, 1.0, 2.0, 3.0]

    # the copy has its values as plain attributes now
    twin.energy = 50.0
    assert twin.energy == 50.0
    assert agents[1].energy == 1.0


def test_agents_with_their_own_getstate_keep_their_rows():
    """A copied model re-links agents whose own state leaves out private attributes."""

    class Shy(Agent):
        energy = AgentColumn(float)

        def __getstate__(self):
            return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    model = Model(rng=1)
    for energy in (10.0, 20.0, 30.0):
        Shy(model).energy = energy
    model.data_registry.track_agents_numpy(Shy, "shy")

    clone = copy.deepcopy(model)
    clones = list(clone.agents)
    assert [a.energy for a in clones] == [10.0, 20.0, 30.0]

    clones[0].energy = -1.0
    assert clone.data_registry["shy"].column("energy").tolist() == [-1.0, 20.0, 30.0]
    assert model.data_registry["shy"].column("energy").tolist() == [10.0, 20.0, 30.0]


def test_snapshot_of_several_classes_pairs_ids_with_values():
    """A dataset over a class and its subclasses records each agent's own values."""

    class Cow(Agent):
        energy = AgentColumn(float)

    class Calf(Cow):
        pass

    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(Cow, "cows")
    recorder = DataRecorder(model, {"cows": RecordingPolicy()})
    herd = [Cow(model), Calf(model), Cow(model), Calf(model), Cow(model)]
    for agent in herd:
        agent.energy = agent.unique_id * 10.0
    assert len(dataset) == 5

    herd[0].remove()  # the last cow takes its row
    assert len(dataset) == 4
    snapshot = dataset.take_snapshot(0)
    ids = snapshot.column("unique_id").to_pylist()
    assert ids == dataset.agent_ids.tolist() == [5, 3, 2, 4]
    assert snapshot.column("energy").to_pylist() == [50.0, 30.0, 20.0, 40.0]

    model.run_for(1)
    frame = recorder.get_table_dataframe("cows")
    assert (frame["energy"] == frame["unique_id"] * 10.0).all()
    assert sorted(frame["unique_id"]) == [2, 3, 4, 5]

    # a single value reaches the agents of every class
    dataset.set_column("energy", 1.0)
    assert [a.energy for a in herd[1:]] == [1.0] * 4

    # the ids are a new array on every access, also for a single class
    calves = model.data_registry.track_agents_numpy(Calf, "calves")
    ids = calves.agent_ids
    ids[:] = 0
    assert calves.agent_ids.tolist() == [2, 4]


def test_string_column_takes_str_subclasses_and_pandas_strings():
    """A (str, Enum) member is stored as its characters, and pandas strings fit."""

    # not a StrEnum on purpose: str() of this kind of member is its name
    class State(str, enum.Enum):  # noqa: UP042
        SUSCEPTIBLE = "susceptible"
        INFECTED = "infected"

    class Person(Agent):
        state = AgentColumn("U11", default="susceptible")

    model = Model(rng=1)
    person, other = Person(model), Person(model)
    dataset = model.data_registry.track_agents_numpy(Person, "people")

    # str(State.INFECTED) is "State.INFECTED", which is not what the member equals
    person.state = State.INFECTED
    assert person.state == "infected"
    assert person.state == State.INFECTED
    dataset.set_column("state", [State.SUSCEPTIBLE, State.INFECTED])
    assert dataset.column("state").tolist() == ["susceptible", "infected"]
    dataset.set_column("state", State.INFECTED)
    assert (person.state, other.state) == ("infected", "infected")

    # pandas keeps strings as objects
    people = pd.DataFrame({"state": ["recovered", "susceptible"]})
    dataset.set_column("state", people["state"])
    assert dataset.column("state").tolist() == ["recovered", "susceptible"]
    dataset.set_column("state", people["state"].astype("category"))
    assert (person.state, other.state) == ("recovered", "susceptible")

    for values in (people["state"] + " again", pd.Series(["infected", None]), [1, "x"]):
        with pytest.raises(
            TypeError, match="do not fit the U11 AgentColumn 'state' without changing"
        ):
            dataset.set_column("state", values)
    assert dataset.column("state").tolist() == ["recovered", "susceptible"]


def test_dtypes_arrow_cannot_take_are_refused():
    """A dtype in another byte order, or wider than 64 bits, can't be recorded."""
    swapped = np.dtype(np.int32).newbyteorder()
    with pytest.raises(TypeError, match="which a dataset can't record"):
        AgentColumn(swapped, default=0)
    if np.dtype(np.longdouble).itemsize > 8:
        with pytest.raises(TypeError, match="which a dataset can't record"):
            AgentColumn(np.longdouble)

    # half and single precision floats are fine
    assert AgentColumn(np.float16).dtype == np.float16
    assert AgentColumn(np.float32).dtype == np.float32


def test_float16_values_into_an_int_column_give_no_warning():
    """The range check compares in double precision, whatever the values' dtype."""

    class Counter(Agent):
        count = AgentColumn(int, default=0)

    model = Model(rng=1)
    Counter.create_agents(model, 3)
    dataset = model.data_registry.track_agents_numpy(Counter, "counters")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dataset.set_column("count", np.array([1, 2, 3], dtype=np.float16))
        with pytest.raises(TypeError, match="do not fit the int64 AgentColumn"):
            dataset.set_column("count", np.array([1, 2.5, 3], dtype=np.float16))
    assert dataset.column("count").tolist() == [1, 2, 3]


def test_column_added_after_class_creation_raises_at_first_use():
    """Without a dataset the mistake still shows, at the first read or write."""

    class Late(Agent):
        pass

    Late.energy = AgentColumn(float)
    Late.age = AgentColumn(int, default=0)
    agent = Late(Model(rng=1))

    message = (
        "this AgentColumn was added to the agent class after the class was created"
    )
    with pytest.raises(TypeError, match=message):
        agent.energy = 2.5
    with pytest.raises(TypeError, match=message):
        _ = agent.age
    assert None not in agent.__dict__


def test_init_subclass_without_super_is_reported():
    """A class that Agent.__init_subclass__ never saw can't silently get no rows."""

    class HasEnergy:
        energy = AgentColumn(float)

    class Animal(Agent):
        registry: ClassVar[list] = []

        def __init_subclass__(cls, **kwargs):
            Animal.registry.append(cls)  # and no super().__init_subclass__()

    class Sheep(Animal, HasEnergy):
        pass

    model = Model(rng=1)
    with pytest.raises(
        TypeError,
        match=r"Sheep declares AgentColumn attributes, but Agent.__init_subclass__ "
        r"did not run for it; a base class that defines __init_subclass__ has to "
        r"call super\(\).__init_subclass__\(\)",
    ):
        model.data_registry.track_agents_numpy(Sheep, "sheep")
