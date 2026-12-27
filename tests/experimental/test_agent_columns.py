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
    Recorder,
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


def _rows(model, agent_class):
    """Return the storage of the agents of one exact class."""
    return model.agent_tables._by_class[agent_class]


def _write(table, field, values):
    """Write values for all agents of a table, in the order of its columns."""
    table.update(lambda t: {field: values})


def test_field_order_per_model():
    """Models that select the fields in a different order keep their own columns.

    Regression test for #4415: a second model tracking the fields in reverse
    order made the first model's agents read and write the wrong columns.
    """

    def make_model(fields, energy, wealth):
        model = Model(rng=7)
        model.states.track_agents_numpy(_Forager, "state", fields=fields)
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
    state_1 = first.states["state"]
    state_2 = second.states["state"]
    assert state_1.columns == ["unique_id", "energy", "wealth"]
    assert state_2.columns == ["unique_id", "wealth", "energy"]
    table_1 = first.agent_tables[_Forager]
    table_2 = second.agent_tables[_Forager]
    assert table_1["energy"].tolist() == [11.0]
    assert table_1["wealth"].tolist() == [20.0]
    assert table_2["energy"].tolist() == [30.0]
    assert table_2["wealth"].tolist() == [41.0]
    assert (forager_1.energy, forager_1.wealth) == (11.0, 20.0)
    assert (forager_2.energy, forager_2.wealth) == (30.0, 41.0)


def test_agents_created_before_the_state_are_included():
    """The state can be created after the agents; it sees all of them."""
    model = Model(rng=1)
    early = [_Forager(model, energy=float(i)) for i in range(3)]
    state = model.states.track_agents_numpy(_Forager, "foragers", "energy")
    table = model.agent_tables[_Forager]
    late = _Forager(model, energy=9.0)

    assert state.active_agents == [*early, late]
    assert table["energy"].tolist() == [0.0, 1.0, 2.0, 9.0]
    assert state.agent_ids.tolist() == [a.unique_id for a in [*early, late]]

    early[0].energy = 5.0
    assert table["energy"][0] == 5.0


def test_subclass_agents_are_included():
    """A state over a class includes its subclasses, also one with an extra column."""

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
    cows = model.states.track_agents_numpy(Cow, "cows")
    bulls = model.states.track_agents_numpy(Bull, "bulls")
    cow = Cow(model, 4.0)
    calf = Calf(model, 1.0)
    bull = Bull(model, 6.0, 9.0)

    # each exact class has its own rows in the model
    assert set(model.agent_tables._by_class) == {Cow, Calf, Bull}
    assert sorted(_rows(model, Bull).columns) == ["energy", "strength"]

    assert cows._attributes == ["energy"]
    assert cows.active_agents == [cow, calf, bull]
    assert model.agent_tables[Cow]["energy"].tolist() == [4.0, 1.0, 6.0]
    assert bulls._attributes == ["energy", "strength"]
    assert bulls.active_agents == [bull]
    assert model.agent_tables[Bull]["strength"].tolist() == [9.0]

    # a subclass that redefines a column as something else is refused, since
    # states over Cow would miss the attribute for its agents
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
        model.states.track_agents_numpy(Cow, "strength", "strength")


def test_value_set_before_super_init():
    """A value assigned before super().__init__() is moved into the agent's row."""

    class Cow(Agent):
        energy = AgentColumn(float)

        def __init__(self, model, energy):
            self.energy = energy
            super().__init__(model)

    model = Model(rng=1)
    table = model.agent_tables[Cow]
    cow = Cow(model, 4.0)
    assert table["energy"].tolist() == [4.0]
    assert "energy" not in cow.__dict__
    cow.energy = 5.0
    assert table["energy"].tolist() == [5.0]


def test_removed_agent_keeps_its_values():
    """An agent removed from the model keeps its values as plain attributes."""
    model = Model(rng=1)
    state = model.states.track_agents_numpy(_Forager, "foragers")
    table = model.agent_tables[_Forager]
    first, second, last = (_Forager(model, float(i), 10.0 * i) for i in range(3))

    first.remove()
    assert (first.energy, first.wealth) == (0.0, 0.0)
    assert first.__dict__["energy"] == 0.0

    # swap-with-last: the last agent's row fills the gap
    assert state.active_agents == [last, second]
    assert table["energy"].tolist() == [2.0, 1.0]
    assert table["wealth"].tolist() == [20.0, 10.0]
    assert (last.energy, second.energy) == (2.0, 1.0)

    # the removed agent's attributes no longer touch the columns
    first.energy = 7.0
    assert first.energy == 7.0
    assert table["energy"].tolist() == [2.0, 1.0]

    # removing twice works, as for any agent
    first.remove()
    assert len(state) == 2


def test_remove_all_agents_and_registry_close_keep_values():
    """remove_all_agents releases values; closing the registry keeps the columns."""
    model = Model(rng=1)
    state = model.states.track_agents_numpy(_Forager, "foragers")
    agents = [_Forager(model, float(i), 1.0) for i in range(3)]

    model.remove_all_agents()
    assert len(state) == 0
    assert len(_rows(model, _Forager)) == 0
    assert [a.energy for a in agents] == [0.0, 1.0, 2.0]

    # the state stays open and sees new agents
    survivors = [_Forager(model, 5.0, 1.0) for _ in range(2)]
    assert model.agent_tables[_Forager]["energy"].tolist() == [5.0, 5.0]

    model.states.close()
    assert [a.energy for a in survivors] == [5.0, 5.0]
    with pytest.raises(RuntimeError, match="State 'foragers' has been closed"):
        _ = state.active_agents
    # the table of the class does not depend on the registry
    assert model.agent_tables[_Forager]["energy"].tolist() == [5.0, 5.0]

    # agents still in the model keep their rows, so a state created after
    # closing includes them together with new agents
    late = _Forager(model, 9.0, 1.0)
    again = model.states.track_agents_numpy(_Forager, "again", "energy")
    assert model.agent_tables[_Forager]["energy"].tolist() == [5.0, 5.0, 9.0]
    assert again.active_agents == [*survivors, late]


@pytest.mark.parametrize(
    "duplicate",
    [copy.deepcopy, lambda model: pickle.loads(pickle.dumps(model))],  # noqa: S301
    ids=["deepcopy", "pickle"],
)
def test_copied_model_has_its_own_columns(duplicate):
    """A deepcopy or unpickled model reads and writes its own columns."""
    model = Model(rng=42)
    model.states.track_agents_numpy(_Forager, "foragers")
    for i in range(3):
        _Forager(model, float(i), 1.0)

    clone = duplicate(model)
    assert clone.states.model is clone
    clone_state = clone.states["foragers"]
    clone_table = clone.agent_tables[_Forager]
    assert clone_table is not model.agent_tables[_Forager]
    assert clone_state.active_agents == list(clone.agents)
    assert clone_table["energy"].tolist() == [0.0, 1.0, 2.0]
    assert clone_table["wealth"].tolist() == [1.0, 1.0, 1.0]

    clone_table.update(lambda t: {"energy": -1.0})
    assert [a.energy for a in clone.agents] == [-1.0, -1.0, -1.0]
    assert [a.energy for a in model.agents] == [0.0, 1.0, 2.0]
    assert model.agent_tables[_Forager]["energy"].tolist() == [0.0, 1.0, 2.0]

    # agents created and removed after copying use the clone's table
    _Forager(clone, 7.0)
    next(iter(clone.agents)).remove()
    assert sorted(clone_table["energy"].tolist()) == [-1.0, -1.0, 7.0]
    assert clone_state.take_snapshot(0).num_rows == 3
    assert len(model.states["foragers"]) == 3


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
    state = model.states.track_agents_numpy(Sheep, "sheep")
    table = model.agent_tables[Sheep]
    sheep = Sheep(model)
    assert math.isnan(sheep.energy)
    assert sheep.age == 0
    # reads give Python scalars, as plain attributes do
    assert sheep.alive is True
    assert type(sheep.age) is int
    assert table["age"].dtype == np.int64
    assert table["alive"].dtype == np.bool_
    # each column is recorded in its own type
    assert state.schema.names == ["unique_id", "energy", "age", "alive"]
    assert [str(t) for t in state.schema.types] == [
        "int64",
        "double",
        "int64",
        "bool",
    ]

    # an agent outside any model's table reads the default too
    assert math.isnan(Sheep.__new__(Sheep).energy)


def test_column_is_a_copy_and_update_writes():
    """table[field] gives a copy; update() writes values to the agents."""
    model = Model(rng=1)
    agents = [_Forager(model, 1.0, float(i)) for i in range(4)]
    table = model.agent_tables[_Forager]  # no state needed

    wealth = table["wealth"]
    wealth *= 2
    assert [a.wealth for a in agents] == [0.0, 1.0, 2.0, 3.0]  # only the copy changed

    assert table.update(lambda t: {"wealth": t["wealth"] * 2}) is None
    assert [a.wealth for a in agents] == [0.0, 2.0, 4.0, 6.0]

    agents[1].wealth = 100.0
    assert wealth[1] == 2.0

    # a single value goes to every agent
    table.update(lambda t: {"energy": 5.0})
    assert [a.energy for a in agents] == [5.0] * 4

    with pytest.raises(
        ValueError,
        match=r"'wealth' of _Forager takes one value or 4 values, one per agent; "
        r"got an array of shape \(3,\)",
    ):
        table.update(lambda t: {"wealth": [1.0, 2.0, 3.0]})
    assert [a.wealth for a in agents] == [0.0, 100.0, 4.0, 6.0]

    # a row of values is not one value per agent
    with pytest.raises(ValueError, match=r"got an array of shape \(1, 4\)"):
        table.update(lambda t: {"wealth": [[1.0, 2.0, 3.0, 4.0]]})
    assert [a.wealth for a in agents] == [0.0, 100.0, 4.0, 6.0]

    message = (
        "'unknown' is not a column of _Forager; its columns are 'energy', 'wealth'"
    )
    with pytest.raises(KeyError, match=message):
        table["unknown"]
    with pytest.raises(KeyError, match=message):
        table.update(lambda t: {"unknown": 1.0})
    with pytest.raises(KeyError, match=message):
        table.set("unknown", 1.0, unique_ids=[1])


def test_array_from_the_table_never_reaches_the_agents():
    """An array fetched earlier stays harmless when agents are added and removed."""
    model = Model(rng=1)
    agents = [_Forager(model, float(i)) for i in range(100)]
    table = model.agent_tables[_Forager]
    energy = table["energy"]

    # while the rows still have the arrays they had when the values were read
    energy[:] = -1.0
    assert -1.0 not in [a.energy for a in model.agents]

    agents[0].remove()  # the last row moves into the gap
    for _ in range(2):
        _Forager(model, 7.0)  # the rows grow past their first capacity
    assert _rows(model, _Forager).capacity > 100

    energy[:] = -2.0
    assert -2.0 not in [a.energy for a in model.agents]

    # the old array no longer has one value per agent, so writing it is refused
    with pytest.raises(ValueError, match="takes one value or 101 values"):
        table.update(lambda t: {"energy": energy})
    assert -2.0 not in [a.energy for a in model.agents]


def test_table_of_a_class_covers_its_subclasses():
    """The table of a class reads and writes the agents of its subclasses too."""

    class Cow(Agent):
        energy = AgentColumn(float)

    class Calf(Cow):
        milk = AgentColumn(float, default=0.0)

    model = Model(rng=1)
    cow = Cow(model)
    calf = Calf(model)
    other_cow = Cow(model)
    cows = model.agent_tables[Cow]
    calves = model.agent_tables[Calf]

    # the agents of one class come together
    assert cows.agents == [cow, other_cow, calf]
    assert cows.unique_ids.tolist() == [1, 3, 2]
    cows.update(lambda t: {"energy": [1.0, 2.0, 3.0]})
    assert (cow.energy, other_cow.energy, calf.energy) == (1.0, 2.0, 3.0)
    assert cows["energy"].tolist() == [1.0, 2.0, 3.0]

    # the table of the subclass is only its agents, with the column it adds
    assert (len(cows), len(calves)) == (3, 1)
    assert (cows.fields, calves.fields) == (["energy"], ["energy", "milk"])
    assert calves.agents == [calf]
    calves.update(lambda t: {"energy": t["energy"] * 2, "milk": 1.5})
    assert (calf.energy, calf.milk, cow.energy) == (6.0, 1.5, 1.0)
    with pytest.raises(KeyError, match="'milk' is not a column of Cow"):
        cows["milk"]

    # a state over the class records the same agents
    state = model.states.track_agents_numpy(Cow, "cows")
    assert state.active_agents == cows.agents
    assert state.agent_ids.tolist() == [1, 3, 2]


def test_update_follows_the_rules_of_the_columns():
    """update() refuses values that would change, and then writes nothing."""

    class Counter(Agent):
        count = AgentColumn(int, default=0)
        alive = AgentColumn(bool, default=True)
        score = AgentColumn(float)

    model = Model(rng=1)
    Counter.create_agents(model, 2)
    table = model.agent_tables[Counter]

    _write(table, "count", [1.0, 2.0])  # integral floats are fine
    assert table["count"].tolist() == [1, 2]
    assert table["count"].dtype == np.int64

    with pytest.raises(
        TypeError,
        match="values of dtype float64 do not fit the int64 AgentColumn 'count' "
        "without changing",
    ):
        _write(table, "count", [5, 2.9])
    assert table["count"].tolist() == [1, 2]

    with pytest.raises(TypeError, match="do not fit the bool AgentColumn 'alive'"):
        _write(table, "alive", [1, 0])
    _write(table, "alive", [False, True])
    assert table["alive"].tolist() == [False, True]

    with pytest.raises(
        TypeError, match="cannot be stored in the float64 AgentColumn 'score'"
    ):
        _write(table, "score", ["high", "low"])
    _write(table, "score", [1, 2])  # ints fit a float column
    assert table["score"].tolist() == [1.0, 2.0]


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
        model.states.track_agents_numpy(Cow, "cows")
    with pytest.raises(
        ValueError,
        match="'energy' not declared as AgentColumn on Cow; declare it in the "
        "class body, for example `energy = AgentColumn\\(float\\)`",
    ):
        model.states.track_agents_numpy(Cow, "cows", "energy")

    assert Cow.__dict__["energy"] is user_property
    assert Cow._mesa_has_columns is False
    assert "_mesa_column_row" not in cow.__dict__
    assert cow.energy == 4.0
    assert "cows" not in model.states
    assert model.agent_tables._by_class == {}
    with pytest.raises(KeyError, match="Cow declares no AgentColumn attributes"):
        model.agent_tables[Cow]


def test_table_grows_and_keeps_integer_ids():
    """The table grows past its first capacity with ids staying integers."""
    model = Model(rng=1)
    state = model.states.track_agents_numpy(_Forager, "foragers", "energy")
    agents = [_Forager(model, float(i)) for i in range(250)]
    table = model.agent_tables[_Forager]

    assert isinstance(table, AgentTable)
    assert _rows(model, _Forager).capacity >= 250
    assert table["energy"].tolist() == [float(i) for i in range(250)]
    assert np.issubdtype(table.unique_ids.dtype, np.integer)
    assert table.unique_ids.tolist() == [a.unique_id for a in agents]
    assert state.agent_ids.tolist() == [a.unique_id for a in agents]
    assert repr(table) == (
        "AgentTable(_Forager, agents=250, columns=['energy', 'wealth'])"
    )
    assert repr(model.agent_tables) == "AgentTables(_Forager: 250)"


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
        self.states.track_agents_numpy(_Walker, "walkers", fields=["wealth", "energy"])
        _Walker.create_agents(self, 5)
        self.recorder = Recorder(self)
        self.walkers = self.recorder.record(self.states["walkers"])

    def step(self):
        for agent in self.agents.shuffle():
            agent.wealth += self.random.random()
            agent.energy -= 0.25
        next(iter(self.agents)).remove()
        _Walker(self)


def test_recording_matches_the_patched_state():
    """Recorder gives the same frame as the class-patching state on main.

    The expected values were recorded on upstream/main (ab5911df) with the same
    model, tracked with ``track_agents_numpy(..., dtype=float)`` on an agent
    class without declarations.
    """
    model = _WalkerModel()
    model.run_for(3)
    df = model.walkers.to_pandas()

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
        model.states.track_agents_numpy(_Forager, "x", "energy", n=10, dtype=int)
    # a keyword it never took is not reported as one that was removed
    with pytest.raises(
        TypeError,
        match=r"track_agents_numpy\(\) got an unexpected keyword argument 'field'",
    ):
        model.states.track_agents_numpy(_Forager, "x", field="energy")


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
    table = model.agent_tables[Counter]
    with pytest.raises(TypeError, match="'x' does not fit the int64 AgentColumn"):
        Counter(model, count="x")
    assert len(model.agents) == 1
    assert table["count"].tolist() == [3]
    assert table["alive"].tolist() == [True]
    Counter(model, count=5)
    assert table["count"].tolist() == [3, 5]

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
    assert len(model.agent_tables[Pair]) == 0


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
    assert set(model.agent_tables._by_class) == {Sheep, Lamb, Wolf}

    state = model.states.track_agents_numpy(Sheep, "sheep", "energy")
    assert state.active_agents == [sheep, lamb]
    _write(model.agent_tables[Sheep], "energy", 9.0)
    assert (sheep.energy, lamb.energy, wolf.energy) == (9.0, 9.0, 5.0)

    sheep.remove()
    assert state.active_agents == [lamb]
    assert sheep.energy == 9.0


def test_dtypes_a_state_cannot_record_are_refused():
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
    state = model.states.track_agents_numpy(Person, "people")
    table = model.agent_tables[Person]

    assert person.state == "susceptible"
    assert type(person.state) is str
    person.state = "recovered"
    assert table["state"].tolist() == ["recovered", "infected"]

    for value in ("asymptomatic", None, 3):
        with pytest.raises(
            TypeError, match="does not fit the U11 AgentColumn 'state' without changing"
        ):
            person.state = value
    with pytest.raises(
        TypeError, match="values of dtype U12 do not fit the U11 AgentColumn 'state'"
    ):
        _write(table, "state", ["asymptomatic", "infected"])
    with pytest.raises(
        TypeError, match="values of dtype int64 do not fit the U11 AgentColumn 'state'"
    ):
        _write(table, "state", [1, 2])
    assert table["state"].tolist() == ["recovered", "infected"]

    snapshot = state.take_snapshot(0)
    assert snapshot.column("state").to_pylist() == ["recovered", "infected"]

    _write(table, "state", "dead")
    assert (person.state, other.state) == ("dead", "dead")

    # a value that is too long before super().__init__() leaves no agent behind
    with pytest.raises(
        TypeError, match="'asymptomatic' does not fit the U11 AgentColumn 'state'"
    ):
        Person(model, "asymptomatic")
    assert len(model.agents) == 2
    assert len(state) == 2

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
    state = model.states.track_agents_numpy(Person, "people")
    table = model.agent_tables[Person]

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
            _write(table, "age", values)
    for values in (
        [2**63, 1],
        [1e30, 1.0],
        [2.0**63, 0.0],
        np.array([2**63, 1], dtype=np.uint64),
    ):
        with pytest.raises(TypeError, match="do not fit the int64 AgentColumn 'count'"):
            _write(table, "count", values)
    assert table["age"].tolist() == [200, 255]
    assert table["count"].tolist() == [0, 0]

    # the ends of the range fit
    _write(table, "age", [0, 255])
    _write(table, "count", [-(2.0**63), 2.0**62])
    assert table["age"].tolist() == [0, 255]
    assert table["count"].tolist() == [-(2**63), 2**62]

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
    assert len(state) == 2


def test_int_column_refuses_nan_and_infinity():
    """NaN and infinity are not integers; a float column keeps them."""

    class Counter(Agent):
        count = AgentColumn(int, default=0)
        score = AgentColumn(float)

    model = Model(rng=1)
    first, second = Counter(model), Counter(model)
    table = model.agent_tables[Counter]

    for values in ([1.0, math.inf], [-math.inf, 1.0], [math.nan, 1.0]):
        with pytest.raises(TypeError, match="do not fit the int64 AgentColumn 'count'"):
            _write(table, "count", values)
    for value in (math.inf, math.nan):
        with pytest.raises(
            TypeError, match="does not fit the int64 AgentColumn 'count'"
        ):
            first.count = value
    assert table["count"].tolist() == [0, 0]

    _write(table, "score", [math.nan, math.inf])
    assert math.isnan(first.score)
    assert second.score == math.inf

    with pytest.raises(TypeError, match="do not fit the float64 AgentColumn 'score'"):
        _write(table, "score", [1 + 2j, 1])


def test_numpy_booleans_are_taken_like_python_booleans():
    """The result of a NumPy comparison is stored as a Python bool would be."""

    class Counter(Agent):
        count = AgentColumn(int, default=0)
        alive = AgentColumn(bool, default=True)

    model = Model(rng=1)
    counter = Counter(model)
    table = model.agent_tables[Counter]

    counter.alive = np.float64(0.2) > 0.5
    assert counter.alive is False
    counter.count = np.True_  # as True, which is an int in Python
    assert counter.count == 1
    assert type(counter.count) is int

    _write(table, "count", [False])
    assert table["count"].tolist() == [0]

    counter.count = 7
    counter.remove()
    assert type(counter.count) is int
    assert type(counter.alive) is bool


def test_update_with_no_agents():
    """An empty list is fine for every column when there are no agents."""

    class Wolf(Agent):
        hungry = AgentColumn(bool, default=False)
        kills = AgentColumn(int, default=0)
        energy = AgentColumn(float)
        den = AgentColumn("U8", default="")

    model = Model(rng=1)
    table = model.agent_tables[Wolf]

    for field, dtype in (
        ("hungry", bool),
        ("kills", np.int64),
        ("energy", np.float64),
        ("den", "U8"),
    ):
        _write(table, field, [])
        _write(table, field, np.array([]))
        assert table[field].dtype == np.dtype(dtype)
        assert len(table[field]) == 0

    wolf = Wolf(model)
    wolf.remove()  # the rows of the class exist now, and there are none
    _write(table, "hungry", [])

    Wolf(model)
    with pytest.raises(ValueError, match="got an array of shape \\(0,\\)"):
        _write(table, "hungry", [])


def test_subclass_can_change_the_default_but_not_the_dtype():
    """A state over the base class has one type per column for all its agents."""

    class Animal(Agent):
        energy = AgentColumn(float, default=10.0)

    class Robot(Animal):
        energy = AgentColumn(float, default=100.0)

    class Toy(Animal):
        energy = AgentColumn(int, default=1)

    model = Model(rng=1)
    Animal(model)
    Robot(model)
    state = model.states.track_agents_numpy(Animal, "animals")
    assert model.agent_tables[Animal]["energy"].tolist() == [10.0, 100.0]

    with pytest.raises(
        TypeError,
        match=r"Toy\.energy declares the float64 AgentColumn 'energy' of a base "
        r"class again as int64; a subclass can change the default of a column, "
        r"not its dtype",
    ):
        Toy(model)
    assert len(model.agents) == 2
    assert len(state) == 2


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
        model.states.track_agents_numpy(Late, "late")


def test_closed_state_lets_go_of_the_model():
    """A closed state is empty and does not keep the model or its agents alive."""
    model = Model(rng=1)
    agent = _Forager(model, 3.0)
    state = model.states.track_agents_numpy(_Forager, "foragers")
    model.states.close()

    assert len(state) == 0
    assert repr(state) == "NumpyAgentState(name='foragers', active=0)"
    with pytest.raises(RuntimeError, match="State 'foragers' has been closed"):
        _ = state.agent_ids
    with pytest.raises(RuntimeError, match="State 'foragers' has been closed"):
        state.take_snapshot(0)

    # the columns belong to the model: its agents and its table carry on
    agent.energy += 1.0
    assert agent.energy == 4.0
    assert model.agent_tables[_Forager]["energy"].tolist() == [4.0]

    model_reference = weakref.ref(model)
    del model, agent
    gc.collect()
    assert model_reference() is None


def test_removing_a_copy_of_an_agent_leaves_the_table_alone():
    """copy.copy(agent) shares the agent's row; removing the copy keeps the row."""
    model = Model(rng=1)
    agents = [_Forager(model, float(i)) for i in range(4)]
    state = model.states.track_agents_numpy(_Forager, "foragers", "energy")

    twin = copy.copy(agents[1])
    twin.remove()

    assert state.agent_ids.tolist() == [1, 2, 3, 4]
    assert model.agent_tables[_Forager]["energy"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert [a.energy for a in model.agents] == [0.0, 1.0, 2.0, 3.0]

    # the copy has its values as plain attributes now
    twin.energy = 50.0
    assert twin.energy == 50.0
    assert agents[1].energy == 1.0


def test_removing_original_agent_preserves_copy_column_values():
    """Removing the original must not redirect a shallow copy to another agent's row."""
    model = Model(rng=1)
    alice = _Forager(model, 100.0)
    bob = _Forager(model, 50.0)

    twin = copy.copy(alice)
    alice.remove()

    assert twin.energy == 100.0
    assert twin.wealth == 0.0

    twin.energy = 0.0
    assert bob.energy == 50.0


def test_multiple_shallow_copies_keep_and_detach_column_values():
    """Copies share values until individually removed."""
    model = Model(rng=1)
    alice = _Forager(model, 100.0)
    bob = _Forager(model, 50.0)

    twin = copy.copy(alice)
    triplet = copy.copy(twin)

    alice.remove()

    assert twin.energy == 100.0
    assert triplet.energy == 100.0

    twin.energy = 75.0
    assert triplet.energy == 75.0

    twin.remove()
    triplet.energy = 25.0

    assert twin.energy == 75.0
    assert triplet.energy == 25.0
    assert bob.energy == 50.0


def test_deepcopy_preserves_shallow_copies_of_agents():
    """A shallow copy keeps its shared row after the model is deep-copied."""
    model = Model(rng=1)
    alice = _Forager(model, 100.0)
    bob = _Forager(model, 50.0)
    model.twin = copy.copy(alice)

    clone = copy.deepcopy(model)
    alice_clone = next(a for a in clone.agents if a.unique_id == alice.unique_id)
    bob_clone = next(a for a in clone.agents if a.unique_id == bob.unique_id)
    twin_clone = clone.twin

    alice_clone.remove()

    assert twin_clone.energy == 100.0
    twin_clone.energy = 0.0
    assert bob_clone.energy == 50.0


def test_agents_with_their_own_getstate_keep_their_rows():
    """A copied model re-links agents whose own state leaves out private attributes."""

    class Shy(Agent):
        energy = AgentColumn(float)

        def __getstate__(self):
            return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    model = Model(rng=1)
    for energy in (10.0, 20.0, 30.0):
        Shy(model).energy = energy
    model.states.track_agents_numpy(Shy, "shy")

    clone = copy.deepcopy(model)
    clones = list(clone.agents)
    assert [a.energy for a in clones] == [10.0, 20.0, 30.0]

    clones[0].energy = -1.0
    assert clone.agent_tables[Shy]["energy"].tolist() == [-1.0, 20.0, 30.0]
    assert model.agent_tables[Shy]["energy"].tolist() == [10.0, 20.0, 30.0]
    assert clone.states["shy"].take_snapshot(0).column("energy").to_pylist() == [
        -1.0,
        20.0,
        30.0,
    ]


def test_snapshot_of_several_classes_pairs_ids_with_values():
    """A state over a class and its subclasses records each agent's own values."""

    class Cow(Agent):
        energy = AgentColumn(float)

    class Calf(Cow):
        pass

    model = Model(rng=1)
    state = model.states.track_agents_numpy(Cow, "cows")
    recorded = Recorder(model).record(state)
    herd = [Cow(model), Calf(model), Cow(model), Calf(model), Cow(model)]
    for agent in herd:
        agent.energy = agent.unique_id * 10.0
    assert len(state) == 5

    herd[0].remove()  # the last cow takes its row
    assert len(state) == 4
    snapshot = state.take_snapshot(0)
    ids = snapshot.column("unique_id").to_pylist()
    assert ids == state.agent_ids.tolist() == [5, 3, 2, 4]
    assert snapshot.column("energy").to_pylist() == [50.0, 30.0, 20.0, 40.0]

    model.run_for(1)
    frame = recorded.to_pandas()
    assert (frame["energy"] == frame["unique_id"] * 10.0).all()
    assert sorted(frame["unique_id"]) == [2, 3, 4, 5]

    # a single value reaches the agents of every class
    _write(model.agent_tables[Cow], "energy", 1.0)
    assert [a.energy for a in herd[1:]] == [1.0] * 4

    # the ids are a new array on every access, also for a single class
    calves = model.states.track_agents_numpy(Calf, "calves")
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
    table = model.agent_tables[Person]

    # str(State.INFECTED) is "State.INFECTED", which is not what the member equals
    person.state = State.INFECTED
    assert person.state == "infected"
    assert person.state == State.INFECTED
    _write(table, "state", [State.SUSCEPTIBLE, State.INFECTED])
    assert table["state"].tolist() == ["susceptible", "infected"]
    _write(table, "state", State.INFECTED)
    assert (person.state, other.state) == ("infected", "infected")

    # pandas keeps strings as objects
    people = pd.DataFrame({"state": ["recovered", "susceptible"]})
    _write(table, "state", people["state"])
    assert table["state"].tolist() == ["recovered", "susceptible"]
    _write(table, "state", people["state"].astype("category"))
    assert (person.state, other.state) == ("recovered", "susceptible")

    for values in (people["state"] + " again", pd.Series(["infected", None]), [1, "x"]):
        with pytest.raises(
            TypeError, match="do not fit the U11 AgentColumn 'state' without changing"
        ):
            _write(table, "state", values)
    assert table["state"].tolist() == ["recovered", "susceptible"]


def test_dtypes_arrow_cannot_take_are_refused():
    """A dtype in another byte order, or wider than 64 bits, can't be recorded."""
    swapped = np.dtype(np.int32).newbyteorder()
    with pytest.raises(TypeError, match="which a recorder can't store"):
        AgentColumn(swapped, default=0)
    if np.dtype(np.longdouble).itemsize > 8:
        with pytest.raises(TypeError, match="which a recorder can't store"):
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
    table = model.agent_tables[Counter]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _write(table, "count", np.array([1, 2, 3], dtype=np.float16))
        with pytest.raises(TypeError, match="do not fit the int64 AgentColumn"):
            _write(table, "count", np.array([1, 2.5, 3], dtype=np.float16))
    assert table["count"].tolist() == [1, 2, 3]


def test_column_added_after_class_creation_raises_at_first_use():
    """Without a state the mistake still shows, at the first read or write."""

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
        model.states.track_agents_numpy(Sheep, "sheep")
    with pytest.raises(TypeError, match="Sheep declares AgentColumn attributes, but"):
        model.agent_tables[Sheep]


class _Animal(Agent):
    wealth = AgentColumn(int, default=0)
    age = AgentColumn(int, default=1)


class _Wolf(_Animal):
    pass


class _Sheep(_Animal):
    wool = AgentColumn(float, default=0.0)


def _herd(model):
    """Three wolves with 10, 20, 30 and three sheep with 100, 200, 300."""
    wolves, sheep = [], []
    for i in range(1, 4):
        wolves.append(_Wolf(model))
        wolves[-1].wealth = 10 * i
        sheep.append(_Sheep(model))
        sheep[-1].wealth = 100 * i
    return wolves, sheep


def _wealth(model):
    return {agent.unique_id: agent.wealth for agent in model.agents}


def test_agent_tables_of_a_model():
    """model.agent_tables gives the table of a class, with or without agents."""
    model = Model(rng=1)
    animals = model.agent_tables[_Animal]

    # a class needs no agents yet, and the table is the same object every time
    assert model.agent_tables[_Animal] is animals
    assert len(animals) == 0
    assert animals.agents == []
    assert animals.unique_ids.dtype == np.int64
    assert animals["wealth"].dtype == np.int64
    assert animals.fields == ["wealth", "age"]
    assert animals.agent_type is _Animal

    wolves, sheep = _herd(model)
    assert len(animals) == 6
    assert animals.agents == [*wolves, *sheep]
    assert model.agent_tables[_Wolf].agents == wolves
    assert model.agent_tables[_Sheep].fields == ["wealth", "age", "wool"]
    assert repr(animals) == "AgentTable(_Animal, agents=6, columns=['wealth', 'age'])"
    assert repr(model.agent_tables) == "AgentTables(_Wolf: 3, _Sheep: 3)"

    # another model has its own tables
    assert len(Model(rng=2).agent_tables[_Animal]) == 0

    for agent_class in (Agent, object, int):
        with pytest.raises(KeyError, match="declares no AgentColumn attributes"):
            model.agent_tables[agent_class]
    for key in ("_Wolf", 3, wolves[0]):
        with pytest.raises(KeyError, match="is not an agent class"):
            model.agent_tables[key]
    # neither the tables nor a table can be looped over by accident
    with pytest.raises(TypeError, match=r"not (a container or )?iterable"):
        _ = _Wolf in model.agent_tables
    with pytest.raises(TypeError, match=r"not (a container or )?iterable"):
        _ = "wealth" in animals
    with pytest.raises(TypeError, match=r"not (a container or )?iterable"):
        list(animals)
    # a key that can't be one is reported like any other
    with pytest.raises(KeyError, match="is not an agent class"):
        model.agent_tables[[_Wolf]]
    with pytest.raises(KeyError, match="is not a column of _Animal"):
        animals[["wealth"]]

    # the agents and their ids are handed out as copies
    animals.agents.clear()
    animals.unique_ids[:] = 0
    assert animals.agents == [*wolves, *sheep]
    assert animals.unique_ids.tolist() == [1, 3, 5, 2, 4, 6]
    # also for a single class, where the table has the arrays themselves
    wolf_table = model.agent_tables[_Wolf]
    wolf_table.agents.clear()
    wolf_table.unique_ids[:] = 0
    wolf_table["wealth"][:] = -1
    assert wolf_table.agents == wolves
    assert wolf_table.unique_ids.tolist() == [1, 3, 5]
    assert [a.wealth for a in wolves] == [10, 20, 30]

    # the name belongs to Mesa, as model.agents does
    with pytest.raises(
        AttributeError, match=r"You are trying to set model\.agent_tables"
    ):
        model.agent_tables = {}


def test_update_reads_and_writes_several_columns():
    """The function reads any column and returns one or more, across subclasses."""
    model = Model(rng=1)
    wolves, sheep = _herd(model)
    animals = model.agent_tables[_Animal]

    animals.update(lambda t: {"wealth": t["wealth"] + t["age"]})
    assert [a.wealth for a in wolves] == [11, 21, 31]
    assert [a.wealth for a in sheep] == [101, 201, 301]

    # two columns in one call, calculated from the same values
    animals.update(lambda t: {"wealth": t["wealth"] - t["age"], "age": t["age"] + 1})
    assert [(a.wealth, a.age) for a in wolves] == [(10, 2), (20, 2), (30, 2)]
    assert [(a.wealth, a.age) for a in sheep] == [(100, 2), (200, 2), (300, 2)]

    # the table of a subclass changes only its agents
    model.agent_tables[_Wolf].update(lambda t: {"wealth": t["wealth"] * 2})
    assert [a.wealth for a in wolves] == [20, 40, 60]
    assert [a.wealth for a in sheep] == [100, 200, 300]

    # what the function reads are copies: only what it returns is written
    def spoil(table):
        wealth = table["wealth"]
        wealth[:] = -1
        return {}

    animals.update(spoil)
    assert [a.wealth for a in wolves] == [20, 40, 60]


def test_update_refuses_a_function_that_creates_or_removes_agents():
    """Values can't end up with the wrong agents: the rows may not change."""
    model = Model(rng=1)
    wolves, _sheep = _herd(model)
    animals = model.agent_tables[_Animal]
    message = (
        r"the function passed to update\(\) created or removed agents of _Animal, "
        "so its values no longer belong to the agents; nothing was written"
    )

    # one agent leaves and one comes: the count is the same, the rows are not
    def swap_a_wolf(table):
        wealth = table["wealth"]
        wolves[0].remove()
        wolves.append(_Wolf(model))
        return {"wealth": wealth + 1}

    before = _wealth(model)
    with pytest.raises(RuntimeError, match=message):
        animals.update(swap_a_wolf)
    after = _wealth(model)
    assert after == {**{k: v for k, v in before.items() if k != 1}, 7: 0}

    # the first agent of a subclass that had no rows yet
    class Lamb(_Sheep):
        pass

    with pytest.raises(RuntimeError, match=message):
        animals.update(lambda t: {"wealth": 0} if Lamb(model) else {})
    assert _wealth(model) == {**after, 8: 0}

    # agents of another class are no concern of the table
    wolf_table = model.agent_tables[_Wolf]
    wolf_table.update(lambda t: {"age": 9} if _Sheep(model) else {})
    assert [a.age for a in wolf_table.agents] == [9, 9, 9]

    # values that are only worked out when update() reads them are caught too
    class Late:
        def __array__(self, dtype=None, copy=None):
            wolf_table.agents[0].remove()
            _Wolf(model)
            return np.array([1, 2, 3])

    ages = wolf_table["age"].tolist()
    with pytest.raises(RuntimeError, match="created or removed agents of _Wolf"):
        wolf_table.update(lambda t: {"age": Late()})
    assert sorted(wolf_table["age"].tolist()) == sorted([*ages[1:], 1])

    # a first agent of a class that fails to be created does not count
    class Broken(_Wolf):
        def __init__(self, model):
            self.wealth = "a lot"
            super().__init__(model)

    def try_to_create(table):
        with pytest.raises(TypeError, match="'a lot' does not fit"):
            Broken(model)
        return {"age": 4}

    wolf_table.update(try_to_create)
    assert set(wolf_table["age"].tolist()) == {4}
    assert Broken not in model.agent_tables._by_class

    # only removing an agent, or only creating one, is refused as well
    def only_remove(table):
        table.agents[0].remove()
        return {"age": 0}

    def only_create(table):
        _Wolf(model)
        return {"age": 0}

    for function in (only_remove, only_create):
        with pytest.raises(RuntimeError, match="created or removed agents of _Wolf"):
            wolf_table.update(function)
        assert 0 not in wolf_table["age"].tolist()

    # agents that come and go between two calls of update() are fine
    wolf_table.agents[0].remove()
    _Wolf(model)
    animals.update(lambda t: {"wealth": 5})
    assert set(_wealth(model).values()) == {5}


def test_update_writes_nothing_when_it_fails():
    """Every column is checked before any is written."""
    model = Model(rng=1)
    _herd(model)
    animals = model.agent_tables[_Animal]
    before = (_wealth(model), animals["age"].tolist())

    def unchanged():
        return (_wealth(model), animals["age"].tolist()) == before

    # age alone would be fine
    with pytest.raises(TypeError, match="do not fit the int64 AgentColumn 'wealth'"):
        animals.update(lambda t: {"age": t["age"] + 1, "wealth": t["wealth"] + 0.5})
    assert unchanged()
    with pytest.raises(ValueError, match="'wealth' of _Animal takes one value or 6"):
        animals.update(lambda t: {"age": 7, "wealth": [1, 2]})
    assert unchanged()
    with pytest.raises(KeyError, match="'wool' is not a column of _Animal"):
        animals.update(lambda t: {"age": 7, "wool": 1.0})
    assert unchanged()

    with pytest.raises(
        TypeError,
        match=r"the function passed to update\(\) has to return the new values by "
        r"column name, for example \{'wealth': t\['wealth'\] \+ 1\}; got ndarray",
    ):
        animals.update(lambda t: t["wealth"] + 1)
    with pytest.raises(TypeError, match="got NoneType"):
        animals.update(lambda t: None)
    assert unchanged()

    # an error in the function itself comes through as it is
    with pytest.raises(ZeroDivisionError):
        animals.update(lambda t: {"wealth": 1 // 0})
    assert unchanged()

    # nothing to write is fine
    animals.update(lambda t: {})
    assert unchanged()


def test_set_writes_values_to_the_agents_with_the_unique_ids():
    """Values calculated elsewhere find their agents after the rows have moved."""
    model = Model(rng=1)
    wolves, sheep = _herd(model)
    animals = model.agent_tables[_Animal]

    ids = animals.unique_ids
    richer = animals["wealth"] + 1000
    assert ids.tolist() == [1, 3, 5, 2, 4, 6]

    # nothing has changed: every value goes back to where it was read
    animals.set("wealth", richer, unique_ids=ids)
    assert _wealth(model) == {1: 1010, 2: 1100, 3: 1020, 4: 1200, 5: 1030, 6: 1300}

    # one agent leaves and one comes: the count is the same, the rows are not
    wolves[0].remove()
    newcomer = _Wolf(model)
    assert animals.unique_ids.tolist() == [5, 3, 7, 2, 4, 6]
    before = _wealth(model)
    with pytest.raises(
        KeyError,
        match="_Animal has no agent with unique_id 1; nothing was written",
    ):
        animals.set("wealth", richer + 1000, unique_ids=ids)
    assert _wealth(model) == before

    # without the agent that left, each value reaches its own agent
    still_there = ids != 1
    animals.set("wealth", (richer + 1000)[still_there], unique_ids=ids[still_there])
    assert _wealth(model) == {2: 2100, 3: 2020, 4: 2200, 5: 2030, 6: 2300, 7: 0}
    assert newcomer.wealth == 0  # not named, so not written

    # a few agents, in any order, as a list; and one value for all of them
    animals.set("age", [40, 20], unique_ids=[4, 2])
    assert (sheep[1].age, sheep[0].age, sheep[2].age) == (40, 20, 1)
    animals.set("age", 3, unique_ids=[7, 6])
    assert (newcomer.age, sheep[2].age, sheep[0].age) == (3, 3, 20)
    animals.set("age", [], unique_ids=[])
    animals.set("age", 5, unique_ids=np.array([], dtype=np.int64))

    # the table of a subclass does not reach the other agents
    with pytest.raises(KeyError, match="_Wolf has no agent with unique_id 2"):
        model.agent_tables[_Wolf].set("wealth", 0, unique_ids=[3, 2])
    assert sheep[0].wealth == 2100
    assert wolves[1].wealth == 2020


def test_set_refuses_what_it_cannot_match():
    """Mistakes in the unique ids or the values raise, and nothing is written."""
    model = Model(rng=1)
    _herd(model)
    animals = model.agent_tables[_Animal]
    before = _wealth(model)

    with pytest.raises(
        KeyError,
        match="_Animal has no agent with unique_id 70, 71, 72, 73, 74 and 2 more",
    ):
        animals.set("wealth", 0, unique_ids=[1, *range(70, 77)])
    with pytest.raises(ValueError, match="unique_ids names an agent more than once"):
        animals.set("wealth", [1, 2, 3], unique_ids=[2, 4, 2])
    with pytest.raises(ValueError, match="'wealth' of _Animal takes one value or 2"):
        animals.set("wealth", [1, 2, 3], unique_ids=[2, 4])
    with pytest.raises(TypeError, match="do not fit the int64 AgentColumn 'wealth'"):
        animals.set("wealth", [1.5, 2.0], unique_ids=[2, 4])
    for ids in ([2.0, 4.0], ["2", "4"], 2, [[2, 4]]):
        with pytest.raises(
            TypeError, match="unique_ids has to be a list or 1-D array of integers"
        ):
            animals.set("wealth", 0, unique_ids=ids)
    # an id no agent can have is reported as it was given
    with pytest.raises(KeyError, match=f"no agent with unique_id {2**64 - 1};"):
        animals.set("wealth", 0, unique_ids=np.array([1, 2**64 - 1], dtype=np.uint64))
    # the unique ids have to be given: there is no write by position
    with pytest.raises(TypeError, match="unique_ids"):
        animals.set("wealth", 0)
    assert _wealth(model) == before

    # a table without agents has none of the ids
    empty = Model(rng=2).agent_tables[_Animal]
    with pytest.raises(KeyError, match="_Animal has no agent with unique_id 1"):
        empty.set("wealth", 0, unique_ids=[1])


def test_state_records_what_the_table_holds():
    """A state is only for recording: it takes its values from the table."""
    model = Model(rng=1)
    _herd(model)
    state = model.states.track_agents_numpy(_Animal, "animals", "wealth")
    recorded = Recorder(model).record(state)
    table = model.agent_tables[_Animal]

    assert not hasattr(state, "column")
    assert not hasattr(state, "set_column")
    assert state.agent_ids.tolist() == table.unique_ids.tolist()
    assert state.active_agents == table.agents

    model.run_for(1)
    table.update(lambda t: {"wealth": t["wealth"] * 2})
    model.run_for(1)
    frame = recorded.to_pandas()
    assert frame["wealth"].tolist() == [
        *[10, 20, 30, 100, 200, 300],
        *[20, 40, 60, 200, 400, 600],
    ]
    assert frame["unique_id"].tolist() == [1, 3, 5, 2, 4, 6] * 2


def test_integers_in_a_list_are_stored_exactly():
    """A list NumPy would turn into rounded floats is taken value by value."""

    class Counter(Agent):
        count = AgentColumn(int, default=0)
        score = AgentColumn(float)

    model = Model(rng=1)
    first, second = Counter(model), Counter(model)
    table = model.agent_tables[Counter]

    # NumPy makes [2**53 + 1, 1.0] an array of floats, and 2**53 + 1 is not one
    table.update(lambda t: {"count": [2**53 + 1, 1.0]})
    assert (first.count, second.count) == (2**53 + 1, 1)
    table.set("count", [2**53 + 3, 2.0], unique_ids=[1, 2])
    assert (first.count, second.count) == (2**53 + 3, 2)

    for values in ([2**53 + 1, 1.5], [2**64, 1.0]):
        with pytest.raises(TypeError, match="AgentColumn 'count' without changing"):
            table.update(lambda t, values=values: {"count": values})
    assert (first.count, second.count) == (2**53 + 3, 2)

    # an integer too large for a float is refused for a float column as well
    with pytest.raises(
        TypeError, match="cannot be stored in the float64 AgentColumn 'score'"
    ):
        table.update(lambda t: {"score": 10**400})
