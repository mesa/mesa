"""Test the DataCollector."""

import pickle
import unittest
import warnings
from copy import deepcopy
from functools import partial

import pandas as pd
import pytest

from mesa import Agent, Model
from mesa.datacollection import DataCollector
from mesa.exceptions import TableMissingException


@pytest.mark.parametrize("collect_first", [False, True])
def test_failed_model_reporter_preserves_collected_rows(collect_first):
    """A failed reporter must not append a partial model row."""
    model = Model()
    model.fail = False

    def report(model):
        if model.fail:
            raise ValueError("reporter failed")
        return 2

    collector = DataCollector(
        model_reporters={"first": lambda m: 1, "second": [report, [model]]}
    )
    if collect_first:
        collector.collect(model)
    expected = collector.get_model_vars_dataframe().copy()

    model.fail = True
    with pytest.raises(ValueError, match="reporter failed"):
        collector.collect(model)

    pd.testing.assert_frame_equal(collector.get_model_vars_dataframe(), expected)

    model.fail = False
    collector.collect(model)
    assert collector.model_vars == {
        "first": [1] * (int(collect_first) + 1),
        "second": [2] * (int(collect_first) + 1),
    }


def test_model_reporter_copy_failure_preserves_collected_rows():
    """A deepcopy failure leaves the existing model row intact."""
    model = Model()
    model.value = {"count": 1}
    collector = DataCollector(model_reporters={"first": lambda m: 1, "second": "value"})
    collector.collect(model)

    class FailingCopy:
        def __deepcopy__(self, memo):
            raise ValueError("copy failed")

    model.value = FailingCopy()
    with pytest.raises(ValueError, match="copy failed"):
        collector.collect(model)

    assert collector.model_vars == {"first": [1], "second": [{"count": 1}]}

    model.value = {"count": 2}
    collector.collect(model)
    assert collector.model_vars == {
        "first": [1, 1],
        "second": [{"count": 1}, {"count": 2}],
    }


class _CountingModel(Model):
    """Model whose reporters count how often they are evaluated."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def count(self, *args):
        self.calls += 1
        return self.calls

    @property
    def counted(self):
        return self.count()


@pytest.mark.parametrize(
    "make_reporter",
    [
        lambda m: lambda model: model.count(),
        lambda m: partial(_CountingModel.count, m),
        lambda m: m.count,
        lambda m: [m.count, []],
        lambda m: "counted",
    ],
    ids=["lambda", "partial", "method", "list", "attribute"],
)
def test_model_reporter_evaluated_once_per_collect(make_reporter):
    """Each model reporter runs once per collect(), including the first (#4357)."""
    model = _CountingModel()
    collector = DataCollector(model_reporters={"calls": make_reporter(model)})

    collector.collect(model)
    collector.collect(model)

    assert model.calls == 2
    assert collector.model_vars["calls"] == [1, 2]


def test_resetting_model_reporter_records_first_value():
    """A reporter that resets state records its real value on the first collect()."""

    class Pasture(Model):
        def __init__(self):
            super().__init__()
            self.births = 5

        def report_births(self):
            births, self.births = self.births, 0
            return births

    model = Pasture()
    collector = DataCollector(model_reporters={"Births": model.report_births})
    collector.collect(model)
    model.births = 3
    collector.collect(model)

    assert collector.model_vars["Births"] == [5, 3]


def test_attribute_reporter_error_keeps_original_message():
    """A property that raises AttributeError is reported with its own message."""

    class BrokenModel(Model):
        @property
        def broken(self):
            return self.missing_value

    model = BrokenModel()
    collector = DataCollector(model_reporters={"Broken": "broken"})

    with pytest.raises(AttributeError, match="Model reporter 'Broken' failed") as e:
        collector.collect(model)
    assert "missing_value" in str(e.value)


def test_failed_first_collect_validates_again():
    """A reporter failing on the first collect() is validated on the next call too."""
    model = Model()
    model.fail = True
    collector = DataCollector(
        model_reporters={"value": lambda m: 1 / 0 if m.fail else 1}
    )

    for _ in range(2):
        with pytest.raises(RuntimeError, match="'value' failed validation"):
            collector.collect(model)
    assert not collector._validated

    model.fail = False
    collector.collect(model)
    assert collector._validated
    assert collector.model_vars["value"] == [1]


class MockAgent(Agent):
    """Minimalistic agent for testing purposes."""

    def __init__(self, model, val=0):  # noqa: D107
        super().__init__(model)
        self.val = val
        self.val2 = val

    def step(self):  # D103
        """Increment vals by 1."""
        self.val += 1
        self.val2 += 1

    def double_val(self):  # noqa: D102
        return self.val * 2

    def write_final_values(self):  # D103
        """Write the final value to the appropriate table."""
        row = {"agent_id": self.unique_id, "final_value": self.val}
        self.model.datacollector.add_table_row("Final_Values", row)


class MockAgentA(MockAgent):
    """Agent subclass A for testing agent-type-specific reporters."""

    def __init__(self, model, val=0):  # noqa: D107
        super().__init__(model, val)
        self.type_a_val = val * 2

    def step(self):  # noqa: D102
        super().step()
        self.type_a_val = self.val * 2


class MockAgentB(MockAgent):
    """Agent subclass B for testing agent-type-specific reporters."""

    def __init__(self, model, val=0):  # noqa: D107
        super().__init__(model, val)
        self.type_b_val = val * 3

    def step(self):  # noqa: D102
        super().step()
        self.type_b_val = self.val * 3


@pytest.mark.parametrize("failing_type", [MockAgentA, MockAgentB])
@pytest.mark.parametrize("collection", ["first", "replace", "next_time"])
def test_failed_agenttype_reporter_preserves_snapshots(failing_type, collection):
    """Publish all agent type records together, including on repeated collection."""
    model = Model()
    agents = [MockAgentA(model, val=1), MockAgentB(model, val=2)]
    model.fail = False
    error = ValueError("agent type reporter failed")

    def report(agent):
        if model.fail and type(agent) is failing_type:
            raise error
        return agent.val

    collector = DataCollector(
        agenttype_reporters={
            MockAgentA: {"value": report},
            MockAgentB: {"value": report},
        }
    )
    if collection != "first":
        collector.collect(model)
    if collection == "next_time":
        model.run_for(1)
    expected = deepcopy(collector._agenttype_records)

    for agent in agents:
        agent.val += 10
    model.fail = True
    with pytest.raises(ValueError, match="agent type reporter failed") as exc_info:
        collector.collect(model)
    assert exc_info.value is error
    assert collector._agenttype_records == expected

    model.fail = False
    collector.collect(model)
    expected[model.time] = {
        type(agent): [(model.time, agent.unique_id, agent.val)] for agent in agents
    }
    assert collector._agenttype_records == expected
    for agent in agents:
        frame = collector.get_agenttype_vars_dataframe(type(agent))
        assert frame.loc[(model.time, agent.unique_id), "value"] == agent.val


def agent_function_with_params(agent, multiplier, offset):  # noqa: D103
    return (agent.val * multiplier) + offset


class MockModel(Model):
    """Minimalistic model for testing purposes."""

    def __init__(self):  # noqa: D107
        super().__init__()
        self.model_val = 100

        self.n = 10
        for i in range(1, self.n + 1):
            MockAgent(self, val=i)
        self.datacollector = DataCollector(
            model_reporters={
                "total_agents": lambda m: len(m.agents),
                "model_value": "model_val",
                "model_calc_comp": [self.test_model_calc_comp, [3, 4]],
                "model_calc_fail": [self.test_model_calc_comp, [12, 0]],
            },
            agent_reporters={
                "value": lambda a: a.val,
                "value2": "val2",
                "double_value": MockAgent.double_val,
                "value_with_params": [agent_function_with_params, [2, 3]],
            },
            tables={"Final_Values": ["agent_id", "final_value"]},
        )

    def test_model_calc_comp(self, input1, input2):  # noqa: D102
        if input2 > 0:
            return (self.model_val * input1) / input2
        else:
            # Return None for invalid input (input2 must be positive for division)
            return None

    def step(self):  # noqa: D102
        self.agents.do("step")
        self.datacollector.collect(self)


class MockModelWithAgentTypes(Model):
    """Model for testing agent-type-specific reporters."""

    def __init__(self):  # noqa: D107
        super().__init__()
        self.model_val = 100

        for i in range(10):
            if i % 2 == 0:
                MockAgentA(self, val=i)
            else:
                MockAgentB(self, val=i)

        self.datacollector = DataCollector(
            model_reporters={"total_agents": lambda m: len(m.agents)},
            agent_reporters={"value": lambda a: a.val},
            agenttype_reporters={
                MockAgentA: {"type_a_val": lambda a: a.type_a_val},
                MockAgentB: {"type_b_val": lambda a: a.type_b_val},
            },
        )

    def step(self):  # noqa: D102
        self.agents.do("step")
        self.datacollector.collect(self)


class TestDataCollector(unittest.TestCase):
    """Tests for DataCollector."""

    def setUp(self):
        """Create the model and run it a set number of steps."""
        self.model = MockModel()
        self.model.datacollector.collect(self.model)
        for i in range(7):
            if i == 4:
                self.model.agents[3].remove()
            self.model.run_for(1)

        # Write to table:
        for agent in self.model.agents:
            agent.write_final_values()

    def step_assertion(self, model_var):  # noqa: D102
        for element in model_var:
            if model_var.index(element) < 4:
                assert element == 10
            else:
                assert element == 9

    def test_model_vars(self):
        """Test model-level variable collection."""
        data_collector = self.model.datacollector
        assert "total_agents" in data_collector.model_vars
        assert "model_value" in data_collector.model_vars
        assert "model_calc_comp" in data_collector.model_vars
        assert "model_calc_fail" in data_collector.model_vars
        length = 8
        assert len(data_collector.model_vars["total_agents"]) == length
        assert len(data_collector.model_vars["model_value"]) == length
        assert len(data_collector.model_vars["model_calc_comp"]) == length
        self.step_assertion(data_collector.model_vars["total_agents"])
        for element in data_collector.model_vars["model_value"]:
            assert element == 100
        for element in data_collector.model_vars["model_calc_comp"]:
            assert element == 75
        for element in data_collector.model_vars["model_calc_fail"]:
            assert element is None

    def test_agent_records(self):
        """Test agent-level variable collection."""
        data_collector = self.model.datacollector
        agent_table = data_collector.get_agent_vars_dataframe()

        assert "double_value" in list(agent_table.columns)
        assert "value_with_params" in list(agent_table.columns)

        # Check the double_value column
        for (step, agent_id), value in agent_table["double_value"].items():
            expected_value = (step + agent_id) * 2
            self.assertEqual(value, expected_value)

        # Check the value_with_params column
        for (step, agent_id), value in agent_table["value_with_params"].items():
            expected_value = ((step + agent_id) * 2) + 3
            self.assertEqual(value, expected_value)

        assert len(data_collector._agent_records) == 8
        for step, records in data_collector._agent_records.items():
            if step < 5:
                assert len(records) == 10
            else:
                assert len(records) == 9

            for values in records:
                assert len(values) == 6

        assert "value" in list(agent_table.columns)
        assert "value2" in list(agent_table.columns)
        assert "value3" not in list(agent_table.columns)

        with self.assertRaises(KeyError):
            data_collector._agent_records[8]

    def test_table_rows(self):
        """Test table collection."""
        data_collector = self.model.datacollector
        assert len(data_collector.tables["Final_Values"]) == 2
        assert "agent_id" in data_collector.tables["Final_Values"]
        assert "final_value" in data_collector.tables["Final_Values"]
        for _key, data in data_collector.tables["Final_Values"].items():
            assert len(data) == 9

        with self.assertRaises(Exception):
            data_collector.add_table_row("error_table", {})

        with self.assertRaises(Exception):
            data_collector.add_table_row("Final_Values", {"final_value": 10})

    def test_table_ignore_missing(self):
        """Test table collection with ignore_missing=True."""
        data_collector = self.model.datacollector
        # ["agent_id", "final_value"]

        row = {"agent_id": 999}
        data_collector.add_table_row("Final_Values", row, ignore_missing=True)

        table_df = data_collector.get_table_dataframe("Final_Values")
        # the last row should have 999 and None
        last_row = table_df.iloc[-1]
        self.assertEqual(last_row["agent_id"], 999)

        self.assertTrue(pd.isna(last_row["final_value"]))

    def test_exports(self):
        """Test DataFrame exports."""
        data_collector = self.model.datacollector
        model_vars = data_collector.get_model_vars_dataframe()
        agent_vars = data_collector.get_agent_vars_dataframe()
        table_df = data_collector.get_table_dataframe("Final_Values")
        assert model_vars.shape == (8, 4)
        assert agent_vars.shape == (77, 4)
        assert table_df.shape == (9, 2)

        with self.assertRaises(Exception):
            table_df = data_collector.get_table_dataframe("not a real table")


class TestDataCollectorWithAgentTypes(unittest.TestCase):
    """Tests for DataCollector with agent-type-specific reporters."""

    def setUp(self):
        """Create the model and run it a set number of steps."""
        self.model = MockModelWithAgentTypes()
        for _ in range(5):
            self.model.run_for(1)

    def test_agenttype_vars(self):
        """Test agent-type-specific variable collection."""
        data_collector = self.model.datacollector

        # Test MockAgentA data
        agent_a_data = data_collector.get_agenttype_vars_dataframe(MockAgentA)
        self.assertIn("type_a_val", agent_a_data.columns)
        self.assertNotIn("type_b_val", agent_a_data.columns)
        self.assertEqual(len(agent_a_data), 25)  # 5 agents * 5 steps
        for (step, agent_id), value in agent_a_data["type_a_val"].items():
            expected_value = (agent_id - 1) * 2 + step * 2
            self.assertEqual(value, expected_value)

        # Test MockAgentB data
        agent_b_data = data_collector.get_agenttype_vars_dataframe(MockAgentB)
        self.assertIn("type_b_val", agent_b_data.columns)
        self.assertEqual(len(agent_b_data), 25)  # 5 agents * 5 steps
        for (step, agent_id), value in agent_b_data["type_b_val"].items():
            expected_value = (agent_id - 1) * 3 + step * 3
            self.assertEqual(value, expected_value)

    def test_nonexistent_agenttype(self):
        """Test that requesting data for a non-existent agent type raises a warning."""
        data_collector = self.model.datacollector

        class NonExistentAgent(Agent):
            pass

        with self.assertWarns(UserWarning):
            non_existent_data = data_collector.get_agenttype_vars_dataframe(
                NonExistentAgent
            )
            self.assertTrue(non_existent_data.empty)

    def test_invalid_agent_type_error(self):
        """Test that passing a non-Agent class raises ValueError during collection."""

        class NotAnAgent:
            pass

        dc = DataCollector(agenttype_reporters={NotAnAgent: {"foo": lambda a: 1}})

        with self.assertRaises(ValueError) as cm:
            dc._record_agenttype(self.model, NotAnAgent)

        self.assertIn("not recognized as an Agent type", str(cm.exception))

    def test_agenttype_reporter_string_attribute(self):
        """Test agent-type-specific reporter with string attribute."""
        model = MockModelWithAgentTypes()
        model.datacollector._new_agenttype_reporter(MockAgentA, "string_attr", "val")
        model.run_for(1)

        agent_a_data = model.datacollector.get_agenttype_vars_dataframe(MockAgentA)
        self.assertIn("string_attr", agent_a_data.columns)
        for (_step, agent_id), value in agent_a_data["string_attr"].items():
            expected_value = agent_id
            self.assertEqual(value, expected_value)

    def test_agenttype_reporter_only_collects_that_exact_type(self):
        """Agents of a subclass don't count, with or without agents of the type."""
        for n_direct in (0, 2):
            model = Model()
            for i in range(n_direct):
                MockAgent(model, val=i)
            for i in range(3):
                MockAgentA(model, val=i)
            dc = DataCollector(agenttype_reporters={MockAgent: {"v": lambda a: a.val}})
            dc.collect(model)
            assert len(dc.get_agenttype_vars_dataframe(MockAgent)) == n_direct


def _raise(model):
    raise ValueError("went wrong")


@pytest.mark.parametrize(
    ("reporter", "message"),
    [
        (lambda m: m.nonexistent_attr, "nonexistent_attr"),
        (_raise, "went wrong"),
        ("raising_method", "went wrong"),
        ("nonexistent_attribute", "nonexistent_attribute"),
    ],
)
def test_failing_model_reporter(reporter, message):
    """The error names the reporter and says what went wrong, also for a method."""

    class FailingModel(Model):
        def raising_method(self):
            raise ValueError("went wrong")

    model = FailingModel()
    if reporter == "raising_method":
        reporter = model.raising_method
    with pytest.raises(Exception, match=message) as exc_info:
        DataCollector(model_reporters={"bad": reporter}).collect(model)
    assert "bad" in str(exc_info.value)
    if callable(reporter):
        assert type(exc_info.value) is RuntimeError


def test_agent_reporter_of_a_missing_attribute():
    """It used to be skipped without an error."""
    model = Model()
    Agent(model).wealth = 100
    dc = DataCollector(agent_reporters={"wealth": "wealth", "health": "health"})
    with pytest.raises(AttributeError, match=r"(?s)Agent.*health|health.*Agent"):
        dc.collect(model)


@pytest.mark.parametrize(
    ("reporter", "message"),
    [
        (["not_callable", [1, 2]], r"\[function, \[param1, param2\]\]"),
        ([len], r"\[function, \[param1, param2\]\]"),
        ([len, 1], "list or tuple of parameters"),
    ],
)
def test_malformed_list_reporter(reporter, message):
    """It raises when the collector is made, or when it is changed later."""
    for kwargs in (
        {"model_reporters": {"bad": reporter}},
        {"agent_reporters": {"bad": reporter}},
        {"agenttype_reporters": {MockAgent: {"bad": reporter}}},
    ):
        with pytest.raises(ValueError, match=message) as exc_info:
            DataCollector(**kwargs)
        assert "bad" in str(exc_info.value)

    dc = DataCollector(model_reporters={"bad": lambda m: 1})
    dc._validated = True
    dc.model_reporters["bad"] = reporter
    with pytest.raises(ValueError, match=message):
        dc.collect(Model())


def test_kinds_of_reporters():
    """Attributes, functions, methods, partials and lists with parameters all work."""

    class ReportingModel(Model):
        value = 10

        def double(self):
            return self.value * 2

    model = ReportingModel()
    MockAgent(model, val=3)
    dc = DataCollector(
        model_reporters={
            "attribute": "value",
            "function": lambda m: m.value + 1,
            "method": model.double,
            "partial": partial(lambda m, factor: m.value * factor, factor=3),
            "list": [lambda: 5, []],
        },
        agent_reporters={
            "attribute": "val",
            "function": lambda a: a.val + 1,
            "list": [lambda a, x, config: a.val * x + config["b"], [2, {"b": 1}]],
        },
        agenttype_reporters={MockAgent: {"tuple": [lambda a, x: a.val * x, (4,)]}},
    )
    dc.collect(model)
    assert dc.get_model_vars_dataframe().iloc[0].tolist() == [10, 11, 20, 30, 5]
    assert dc.get_agent_vars_dataframe().iloc[0].tolist() == [3, 4, 7]
    assert dc.get_agenttype_vars_dataframe(MockAgent).iloc[0].tolist() == [12]


def test_mutable_data_independence():
    """Test that mutable agent data is deep-copied, preventing historical records from changing."""

    class MutableAgent(Agent):
        """Agent with mutable list attribute."""

        def __init__(self, model):
            super().__init__(model)
            self.data = []

    class MutableModel(Model):
        """Model that modifies agent data after collection."""

        def __init__(self):
            super().__init__()
            self.agent = MutableAgent(self)
            self.datacollector = DataCollector(agent_reporters={"Data": "data"})

        def step(self):
            self.datacollector.collect(self)
            self.agent.data.append(self.time)  # Modify after collection

    model = MutableModel()

    model.run_for(1)
    model.run_for(1)
    model.run_for(1)

    df = model.datacollector.get_agent_vars_dataframe()

    # Each step should preserve its historical state
    assert df.loc[(1, 1), "Data"] == []
    assert df.loc[(2, 1), "Data"] == [1]
    assert df.loc[(3, 1), "Data"] == [1, 2]


def test_agent_reporters_copy_mutable_values_in_tuples():
    """Mutating a tuple's contents must leave earlier agent snapshots intact."""
    model = Model()
    agent = Agent(model)
    agent.state = ([1], {"score": 10})
    dc = DataCollector(
        agent_reporters={"state": "state"},
        agenttype_reporters={Agent: {"state": "state", "id": "unique_id"}},
    )
    dc.collect(model)

    agent.state[0].append(2)
    agent.state[1]["score"] = 99
    model.run_for(1)
    dc.collect(model)

    expected = [([1], {"score": 10}), ([1, 2], {"score": 99})]
    assert dc.get_agent_vars_dataframe()["state"].tolist() == expected
    assert dc.get_agenttype_vars_dataframe(Agent)["state"].tolist() == expected


def test_get_model_vars_dataframe_no_reporters():
    """Test that get_model_vars_dataframe warns and returns empty DataFrame when no reporters defined."""
    dc = DataCollector()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        df = dc.get_model_vars_dataframe()
        assert len(w) == 1
        assert issubclass(w[0].category, UserWarning)
        assert "No model reporters" in str(w[0].message)

    assert df.empty


def test_get_agent_vars_dataframe_no_reporters():
    """Test that get_agent_vars_dataframe warns and returns empty DataFrame when no reporters defined."""
    dc = DataCollector()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        df = dc.get_agent_vars_dataframe()
        assert len(w) == 1
        assert issubclass(w[0].category, UserWarning)
        assert "No agent reporters" in str(w[0].message)

    assert df.empty


def test_get_agent_vars_dataframe_empty_records():
    """Test that get_agent_vars_dataframe returns an empty DataFrame when no agent data has been recorded."""
    dc = DataCollector(agent_reporters={"energy": lambda a: a.energy})

    # Case 1: Before any collect() call
    df_before = dc.get_agent_vars_dataframe()
    assert df_before.empty
    assert len(df_before) == 0
    assert list(df_before.columns) == ["energy"]
    assert df_before.index.names == ["Step", "AgentID"]

    # Case 2: After collect() on a model with 0 agents
    model = Model()
    dc.collect(model)
    df_after = dc.get_agent_vars_dataframe()
    assert df_after.empty
    assert len(df_after) == 0
    assert list(df_after.columns) == ["energy"]
    assert df_after.index.names == ["Step", "AgentID"]


def test_add_table_row_nonexistent_table():
    """Test that add_table_row raises TableMissingException for nonexistent table."""
    dc = DataCollector()

    with pytest.raises(TableMissingException, match="does not exist"):
        dc.add_table_row("nonexistent", {"col": "val"})


def test_add_table_row_missing_column():
    """Test that add_table_row raises ValueError for missing column."""
    dc = DataCollector(tables={"mytable": ["col_a", "col_b"]})

    with pytest.raises(ValueError, match="missing column"):
        dc.add_table_row("mytable", {"col_a": 1})


@pytest.mark.parametrize("missing_column", ["col_a", "col_b", "col_c"])
@pytest.mark.parametrize("with_existing_row", [False, True])
def test_add_table_row_missing_column_leaves_table_unchanged(
    missing_column, with_existing_row
):
    """Reject incomplete rows without corrupting existing or future table data."""
    dc = DataCollector(tables={"events": ["col_a", "col_b", "col_c"]})
    existing_row = {"col_a": 10, "col_b": 20, "col_c": 30}
    if with_existing_row:
        dc.add_table_row("events", existing_row)
    before = dc.get_table_dataframe("events").copy(deep=True)

    complete_row = {"col_a": 1, "col_b": 2, "col_c": 3}
    incomplete_row = complete_row.copy()
    del incomplete_row[missing_column]
    with pytest.raises(ValueError, match=f"missing column '{missing_column}'"):
        dc.add_table_row("events", incomplete_row)

    pd.testing.assert_frame_equal(dc.get_table_dataframe("events"), before)
    dc.add_table_row("events", complete_row)
    expected_rows = (
        [existing_row, complete_row] if with_existing_row else [complete_row]
    )
    assert dc.get_table_dataframe("events").to_dict("records") == expected_rows


def test_get_table_dataframe_nonexistent():
    """Test that get_table_dataframe raises TableMissingException for nonexistent table."""
    dc = DataCollector()

    with pytest.raises(TableMissingException, match="does not exist"):
        dc.get_table_dataframe("nonexistent")


def test_agent_and_agenttype_reporters_mixed_types():
    """Agent and agent-type collection handles None, mutables, and reporter updates."""

    class Worker(Agent):
        def __init__(self, model, wealth, items):
            super().__init__(model)
            self.wealth = wealth
            self.note = None
            self.items = items

    model = Model()
    w = Worker(model, 10, [1, 2])

    dc = DataCollector(
        agent_reporters={"wealth": "wealth", "note": "note", "items": "items"},
        agenttype_reporters={
            Worker: {"wealth": "wealth", "double": lambda a: a.wealth * 2}
        },
    )
    dc.collect(model)

    # Mutable attributes must remain isolated from later mutations.
    w.items.append(3)
    w.wealth = 25
    model.run_until(1)
    dc._new_agent_reporter("wealth", lambda a: a.wealth + 1)
    dc._new_agenttype_reporter(Worker, "wealth", lambda a: a.wealth * 3)
    dc.collect(model)

    df = dc.get_agent_vars_dataframe()
    assert df.loc[(0.0, w.unique_id), "wealth"] == 10
    assert pd.isna(df.loc[(0.0, w.unique_id), "note"])
    assert df.loc[(0.0, w.unique_id), "items"] == [1, 2]
    assert df.loc[(1.0, w.unique_id), "wealth"] == 26
    assert df.loc[(1.0, w.unique_id), "items"] == [1, 2, 3]

    df_type = dc.get_agenttype_vars_dataframe(Worker)
    assert df_type.loc[(0.0, w.unique_id), "wealth"] == 10
    assert df_type.loc[(1.0, w.unique_id), "wealth"] == 75
    assert df_type.loc[(0.0, w.unique_id), "double"] == 20
    assert df_type.loc[(1.0, w.unique_id), "double"] == 50


def test_agenttype_missing_attribute_and_lambda_attribute_errors():
    """Missing string attributes report context; lambda AttributeErrors pass through."""

    class TypedAgent(Agent):
        pass

    model = Model()
    a = TypedAgent(model)
    a.wealth = 5

    dc_type = DataCollector(
        agenttype_reporters={TypedAgent: {"wealth": "wealth", "missing": "missing"}}
    )
    with pytest.raises(AttributeError, match="has no attribute 'missing'"):
        dc_type.collect(model)

    dc_lambda = DataCollector(
        agent_reporters={"calc": lambda ag: ag.no_such_attr, "wealth": "wealth"}
    )
    with pytest.raises(AttributeError, match="no_such_attr") as exc_info:
        dc_lambda.collect(model)
    assert "reporter:" not in str(exc_info.value)

    dc_lambda_only = DataCollector(agent_reporters={"calc": lambda ag: ag.no_such_attr})
    with pytest.raises(AttributeError, match="no_such_attr") as exc_info_only:
        dc_lambda_only.collect(model)
    assert "reporter:" not in str(exc_info_only.value)


def test_datacollector_pickle_with_string_agent_reporters():
    """DataCollector with string agent and agenttype reporters is picklable."""
    model = Model()
    agent = Agent(model)
    agent.wealth = 42

    dc = DataCollector(
        agent_reporters={"wealth": "wealth"},
        agenttype_reporters={Agent: {"wealth": "wealth"}},
    )
    dc.collect(model)

    restored = pickle.loads(pickle.dumps(dc))  # noqa: S301
    agent.wealth = 99
    model.run_until(1)
    restored.collect(model)

    assert restored.get_agent_vars_dataframe()["wealth"].tolist() == [42, 99]
    assert restored.get_agenttype_vars_dataframe(Agent)["wealth"].tolist() == [42, 99]


if __name__ == "__main__":
    unittest.main()
