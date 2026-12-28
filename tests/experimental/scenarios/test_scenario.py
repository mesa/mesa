"""Tests for the Scenario class and the rescale_samples utility."""

import copy
import dataclasses
import functools
import inspect
import itertools
import json
import pickle
import sys
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import scipy.stats.qmc as qmc

from mesa import Agent, Model
from mesa.experimental.scenarios import Scenario, rescale_samples
from mesa.experimental.scenarios.scenario import PARENT_REPLICATION_ID


def test_scenario():
    """Test Scenario class."""
    scenario = Scenario(a=1, b=2, c=3, rng=42)
    assert scenario.scenario_id == 0
    assert scenario.a == 1
    assert len(scenario) == 3
    assert isinstance(scenario.rng, np.random.Generator)

    d = scenario.to_dict()
    assert d["parameters"]["a"] == 1
    assert d["scenario_id"] == 0
    assert d["replication_id"] is PARENT_REPLICATION_ID

    with pytest.raises(TypeError):
        scenario.c = 4

    with pytest.raises(TypeError):
        del scenario.c

    scenario = Scenario(a=1, b=2, c=3, rng=42)
    assert scenario.scenario_id == 1

    model = Model(scenario=scenario)
    assert model.scenario is scenario

    # The model draws from a copy of the scenario's Generator
    model = Model()
    assert model.rng is not model.scenario.rng
    assert model.rng.bit_generator.state == model.scenario.rng.bit_generator.state

    # A pre-built Generator is copied too, so running the model doesn't advance it
    gen = np.random.default_rng(42)
    scenario = Scenario(rng=gen)
    model = Model(scenario=scenario)
    model.rng.random()
    assert model.rng is not gen
    assert gen.random() == np.random.default_rng(42).random()

    # test we can correctly rebuild the scenario from the to_dict information.
    scenario = Scenario(rng=42, scenario_id=3)
    rebuilt = Scenario.from_dict(scenario.to_dict())

    assert [scenario.rng.random() for _ in range(5)] == [
        rebuilt.rng.random() for _ in range(5)
    ]


@pytest.mark.parametrize("seed", [[np.int64(1), 2], (np.int64(1), 2)])
def test_scenario_json_round_trip_numpy_seed_sequence(seed):
    """A scenario seeded with NumPy integers in a list or tuple survives JSON."""
    scenario = Scenario(rng=seed)
    rebuilt = Scenario.from_dict(json.loads(json.dumps(scenario.to_dict())))

    assert [scenario.rng.random() for _ in range(5)] == [
        rebuilt.rng.random() for _ in range(5)
    ]


@pytest.mark.parametrize("int_type", [int, np.int32, np.int64, np.uint8])
def test_scenario_ids_are_python_ints(int_type):
    """NumPy integer ids become Python ints, so to_dict can be written as JSON."""
    scenario = Scenario(rng=42, scenario_id=int_type(3), replication_id=int_type(1))
    assert type(scenario.scenario_id) is int
    assert type(scenario.replication_id) is int

    data = json.loads(json.dumps(scenario.to_dict()))
    assert data["scenario_id"] == 3
    assert data["replication_id"] == 1


@pytest.mark.parametrize("name", ["scenario_id", "replication_id"])
@pytest.mark.parametrize("value", [1.0, "1", True])
def test_scenario_rejects_non_integer_ids(name, value):
    """An id that is a float, a string or a boolean raises a TypeError."""
    with pytest.raises(TypeError, match=f"{name} must be an integer"):
        Scenario(**{name: value})


def test_scenario_serialization():
    """Test that scenarios can be pickled/unpickled."""
    scenario = Scenario(a=1, rng=42)

    pickled = pickle.dumps(scenario)
    unpickled = pickle.loads(pickled)  # noqa: S301
    assert unpickled.a == scenario.a
    assert unpickled.scenario_id == scenario.scenario_id
    assert unpickled.replication_id == scenario.replication_id
    assert unpickled.seed_sequence.entropy == scenario.seed_sequence.entropy
    assert unpickled._generator_class == scenario._generator_class

    scenario = Scenario(a=1, rng=np.random.default_rng(42))

    pickled = pickle.dumps(scenario)
    unpickled = pickle.loads(pickled)  # noqa: S301
    assert unpickled.a == scenario.a
    assert unpickled.scenario_id == scenario.scenario_id

    # check that drawing random numbers also behaves correctly.
    scenario = Scenario(a=1, rng=42)
    restored = pickle.loads(pickle.dumps(scenario))  # noqa: S301
    assert [scenario.rng.random() for _ in range(5)] == [
        restored.rng.random() for _ in range(5)
    ]

    # test the not implemented error for a non numpy BitGenerator
    scenario = Scenario(rng=42)
    state = list(scenario.__getstate__())
    state[5] = "NotARealBitGenerator"  # the _generator_class slot

    restored = Scenario.__new__(Scenario)
    with pytest.raises(NotImplementedError):
        restored.__setstate__(tuple(state))


def test_scenario_deserialization_rejects_non_generator_rng():
    """Reject serialized RNG values that are not NumPy Generators."""
    scenario = Scenario(rng=42)
    state = list(scenario.__getstate__())
    state[-1] = object()

    restored = Scenario.__new__(Scenario)
    with pytest.raises(
        TypeError, match="serialized scenario rng must be a NumPy Generator"
    ):
        restored.__setstate__(tuple(state))


def test_scenario_deserialization_rejects_mismatched_bit_generator():
    """Reject a serialized Generator with a different bit-generator class."""
    scenario = Scenario(rng=42)
    state = list(scenario.__getstate__())
    state[-1] = np.random.Generator(np.random.Philox(42))

    restored = Scenario.__new__(Scenario)
    with pytest.raises(
        ValueError,
        match="serialized scenario rng does not match its bit generator class",
    ):
        restored.__setstate__(tuple(state))


def test_model_pickle_and_deepcopy_preserve_rng_state_and_aliases():
    """Round-tripped models retain their RNGs and generator relationships."""
    model = Model(rng=42)
    model.rng.random(3)
    model.child = Model(rng=17)
    model.child.rng.random(5)

    restored_models = (
        pickle.loads(pickle.dumps(model)),  # noqa: S301
        copy.deepcopy(model),
    )
    for restored in restored_models:
        for original_model, restored_model in (
            (model, restored),
            (model.child, restored.child),
        ):
            assert restored_model.scenario.rng is not restored_model.rng
            assert (
                restored_model.scenario.seed_sequence
                is restored_model.scenario.rng.bit_generator.seed_seq
            )
            assert (
                restored_model.rng.bit_generator.state
                == original_model.rng.bit_generator.state
            )
            expected_next = copy.deepcopy(original_model.rng).random()
            assert restored_model.rng.random() == expected_next

    # Replacing the public scenario property intentionally permits a separate
    # Scenario RNG; serialization must preserve that distinct object as well.
    model_with_separate_scenario_rng = Model(rng=42)
    model_with_separate_scenario_rng.scenario = Scenario(rng=7)
    model_with_separate_scenario_rng.rng.random(3)
    model_with_separate_scenario_rng.scenario.rng.random(5)

    restored = pickle.loads(pickle.dumps(model_with_separate_scenario_rng))  # noqa: S301
    assert restored.scenario.rng is not restored.rng
    assert (
        restored.scenario.rng.bit_generator.state
        == model_with_separate_scenario_rng.scenario.rng.bit_generator.state
    )
    assert (
        restored.rng.bit_generator.state
        == model_with_separate_scenario_rng.rng.bit_generator.state
    )


def test_agent_scenario_property():
    """Test that agents can access scenario via property."""
    scenario = Scenario(test_param=100, another_param="test", rng=42)
    model = Model(scenario=scenario)
    agent = Agent(model)

    # Agent should have access to scenario
    assert agent.scenario is model.scenario
    assert agent.scenario.test_param == 100
    assert agent.scenario.another_param == "test"

    # Verify it's the same object, not a copy
    assert agent.scenario is agent.model.scenario


def test_scenario_subclassing():
    """Test that Scenario can be subclassed with type-hinted attributes."""

    class MyScenario(Scenario):
        density: float = 0.8
        vision: int = 7
        movement: bool = True

    # Test class-level defaults are picked up
    scenario = MyScenario(rng=42)
    assert scenario.density == 0.8
    assert scenario.vision == 7
    assert scenario.movement is True
    assert isinstance(scenario.rng, np.random.Generator)

    # Test overriding defaults
    scenario = MyScenario(rng=42, density=0.5, vision=10)
    assert scenario.density == 0.5
    assert scenario.vision == 10
    assert scenario.movement is True  # Not overridden, still default


def test_scenario_subclass_with_model():
    """Test that scenario subclasses work correctly with Model."""

    class TestScenario(Scenario):
        citizen_density: float = 0.7
        cop_vision: int = 7

    # Create scenario and pass to model
    scenario = TestScenario(rng=42, citizen_density=0.8)
    model = Model(scenario=scenario)

    # Verify model has correct scenario type
    assert isinstance(model.scenario, TestScenario)
    assert model.scenario.citizen_density == 0.8
    assert model.scenario.cop_vision == 7


def test_scenario_frozen():
    """Test that scenario parameters cannot be modified after initialisation."""

    class MyScenario(Scenario):
        counter: int = 0

    scenario = MyScenario(rng=42)
    assert scenario.counter == 0

    with pytest.raises(TypeError):
        scenario.counter = 5

    with pytest.raises(TypeError):
        del scenario.counter

    # Two scenarios created from the same defaults are independent
    scenario1 = MyScenario(rng=42)
    scenario2 = MyScenario(rng=43, counter=5)
    assert scenario1.counter == 0
    assert scenario2.counter == 5


def test_scenario_spawn_replications():
    """Test that spawn_replications() produces correctly seeded copies."""

    class MyScenario(Scenario):
        density: float = 0.8

    base = MyScenario(rng=42, scenario_id=3)
    replicas = base.spawn_replications(5)

    assert len(replicas) == 5
    for i, r in enumerate(replicas):
        assert r.replication_id == i
        assert r.scenario_id == 3
        assert r.density == 0.8
        assert (
            r.seed_sequence.spawn_key != base.seed_sequence.spawn_key
        )  # derived seed, not the same

    # each replication also has a distinct spawn_key — this is what guarantees
    # independent streams
    assert len({tuple(r.seed_sequence.spawn_key) for r in replicas}) == len(replicas)

    # Seeds are deterministic: same base produces same replicas
    base2 = MyScenario(rng=42, scenario_id=3)
    replicas2 = base2.spawn_replications(5)
    for r1, r2 in zip(replicas, replicas2):
        assert r1.seed_sequence.spawn_key == r2.seed_sequence.spawn_key, (
            "generators are not the same"
        )

    # Replicas are also frozen
    with pytest.raises(TypeError):
        replicas[0].density = 0.5

    # SeedSequence rng works and is reproducible
    base_1 = MyScenario(rng=np.random.SeedSequence(42))
    base_2 = MyScenario(rng=np.random.SeedSequence(42))
    replicas_ss1 = base_1.spawn_replications(3)
    replicas_ss2 = base_2.spawn_replications(3)
    for r1, r2 in zip(replicas_ss1, replicas_ss2):
        assert r1.seed_sequence.spawn_key == r2.seed_sequence.spawn_key, (
            "generators are not the same"
        )

    # Test that a spawned replication behaves correctly after a pickle round trip.
    base = Scenario(rng=42, scenario_id=3)
    child = base.spawn_replications(4)[2]
    restored = pickle.loads(pickle.dumps(child))  # noqa: S301

    assert restored.seed_sequence.spawn_key == child.seed_sequence.spawn_key
    assert [child.rng.random() for _ in range(5)] == [
        restored.rng.random() for _ in range(5)
    ]

    # test that stdlib seeds are different also across spawned replications.
    base = Scenario(rng=42, scenario_id=3)
    reps = base.spawn_replications(4)
    seeds = [r._stdlib_seed for r in reps]
    assert len(set(seeds)) == len(seeds)  # all distinct

    # test that stdlib seed survives a pickling round trip
    child = Scenario(rng=42, scenario_id=3).spawn_replications(4)[1]
    restored = pickle.loads(pickle.dumps(child))  # noqa: S301
    assert restored._stdlib_seed == child._stdlib_seed


def test_stdlib_seed_distinguishes_seeds_that_share_32_bits():
    """Seeds whose first 32 bits of state match still give different streams."""
    # 14375 and 53572 give the same first uint32 from their SeedSequence
    first, second = Scenario(rng=14375), Scenario(rng=53572)
    assert (
        first.seed_sequence.generate_state(1)[0]
        == second.seed_sequence.generate_state(1)[0]
    )
    assert first._stdlib_seed != second._stdlib_seed
    assert Model(rng=14375).random.random() != Model(rng=53572).random.random()


def test_scenario_from():
    """Test that scenario generation from numpy/pandas dataframe."""
    # we don't directly test from_dataframe because its called by from_numpy.
    # create a 100X3 LHS sample on unit interval
    d = 3
    n = 100
    parameter_names = ["a", "b", "c"]
    samples = qmc.LatinHypercube(d).random(n)

    # check scenario generation
    scenarios = Scenario.from_ndarray(samples, parameter_names=parameter_names, rng=42)
    assert len(scenarios) == n
    assert len(scenarios[0]) == d

    for scenario in scenarios:
        values = samples[scenario.scenario_id, :]
        for i, entry in enumerate(parameter_names):
            assert values[i] == getattr(scenario, entry)

    # check replication creation
    replications = 10
    scenarios = Scenario.from_ndarray(
        samples, parameter_names=parameter_names, rng=42, replications=replications
    )
    assert len(scenarios) == n * replications
    assert len(scenarios[0]) == d

    for j, scenario in enumerate(scenarios[0:10]):
        assert scenario.replication_id == j
        values = samples[scenario.scenario_id, :]
        for i, entry in enumerate(parameter_names):
            assert values[i] == getattr(scenario, entry)

    # check if parameter names matches number of columns in numpy array
    with pytest.raises(ValueError):
        Scenario.from_ndarray(samples, parameter_names=[], rng=42)


def test_scenario_from_ndarray_dimensions():
    """1D arrays with one parameter work; other non-2D arrays raise ValueError."""
    densities = np.linspace(0.1, 0.9, 5)
    scenarios = Scenario.from_ndarray(densities, ["density"], rng=42)
    assert len(scenarios) == 5
    for i, scenario in enumerate(scenarios):
        assert scenario.scenario_id == i
        assert scenario.density == densities[i]

    with pytest.raises(ValueError):
        Scenario.from_ndarray(densities, ["density", "other"], rng=42)

    with pytest.raises(ValueError):
        Scenario.from_ndarray(np.zeros((2, 2, 2)), ["a", "b"], rng=42)


def test_scenario_from_dataframe_named_series():
    """A named Series produces scenarios using its name as the parameter."""
    series = pd.Series([0.1, 0.5, 0.9], name="density")
    scenarios = Scenario.from_dataframe(series, rng=42)
    assert len(scenarios) == len(series)
    for i, scenario in enumerate(scenarios):
        assert scenario.scenario_id == i
        assert scenario.density == series.iloc[i]


def test_scenario_from_dataframe_unnamed_series():
    """An unnamed Series raises ValueError."""
    series = pd.Series([0.1, 0.5, 0.9])
    with pytest.raises(ValueError):
        Scenario.from_dataframe(series, rng=42)


def test_scenario_from_seed_sequence_paired_replications():
    """SeedSequence, Generator, and BitGenerator are copied per Scenario and preserve pairing."""
    design = pd.DataFrame({"demand": [100, 200]})
    arr = np.array([[100], [200]])

    # Direct Scenario(rng=seed) construction for SeedSequence, Generator, and BitGenerator
    direct_seed = np.random.SeedSequence(42)
    s1 = Scenario(rng=direct_seed, scenario_id=0, demand=100)
    s2 = Scenario(rng=direct_seed, scenario_id=1, demand=200)
    assert s1.seed_sequence is not direct_seed
    assert s2.seed_sequence is not direct_seed
    assert s1.seed_sequence is not s2.seed_sequence
    r1 = s1.spawn_replications(2)
    r2 = s2.spawn_replications(2)
    assert [r.seed_sequence.spawn_key for r in r1] == [(0,), (1,)]
    assert [r.seed_sequence.spawn_key for r in r2] == [(0,), (1,)]
    assert r1[0].rng.random() == r2[0].rng.random()
    assert r1[1].rng.random() == r2[1].rng.random()
    assert direct_seed.n_children_spawned == 0

    direct_gen = np.random.Generator(np.random.Philox(42))
    g1 = Scenario(rng=direct_gen, scenario_id=0, demand=100)
    g2 = Scenario(rng=direct_gen, scenario_id=1, demand=200)
    assert g1.rng is not direct_gen
    assert g2.rng is not direct_gen
    assert g1.rng is not g2.rng
    gr1 = g1.spawn_replications(2)
    gr2 = g2.spawn_replications(2)
    assert [r.seed_sequence.spawn_key for r in gr1] == [(0,), (1,)]
    assert [r.seed_sequence.spawn_key for r in gr2] == [(0,), (1,)]
    assert g1.rng.random() == g2.rng.random()
    assert direct_gen.bit_generator.seed_seq.n_children_spawned == 0

    direct_bg = np.random.PCG64(42)
    b1 = Scenario(rng=direct_bg, scenario_id=0, demand=100)
    b2 = Scenario(rng=direct_bg, scenario_id=1, demand=200)
    assert b1.rng.bit_generator is not direct_bg
    assert b2.rng.bit_generator is not direct_bg
    assert b1.rng.bit_generator is not b2.rng.bit_generator
    br1 = b1.spawn_replications(2)
    br2 = b2.spawn_replications(2)
    assert [r.seed_sequence.spawn_key for r in br1] == [(0,), (1,)]
    assert [r.seed_sequence.spawn_key for r in br2] == [(0,), (1,)]
    assert direct_bg.seed_seq.n_children_spawned == 0

    seed_df = np.random.SeedSequence(42)
    runs_df = Scenario.from_dataframe(design, rng=seed_df, replications=2)
    assert [run.seed_sequence.spawn_key for run in runs_df] == [(0,), (1,), (0,), (1,)]
    assert runs_df[0].rng.random() == runs_df[2].rng.random()
    assert runs_df[1].rng.random() == runs_df[3].rng.random()
    assert seed_df.n_children_spawned == 0

    seed_arr = np.random.SeedSequence(42)
    runs_arr = Scenario.from_ndarray(
        arr, parameter_names=["demand"], rng=seed_arr, replications=2
    )
    assert [run.seed_sequence.spawn_key for run in runs_arr] == [(0,), (1,), (0,), (1,)]
    assert runs_arr[0].rng.random() == runs_arr[2].rng.random()
    assert runs_arr[1].rng.random() == runs_arr[3].rng.random()
    assert seed_arr.n_children_spawned == 0

    # Generator and BitGenerator with replications preserve pairing and algorithm
    gen = np.random.Generator(np.random.Philox(42))
    runs_gen_rep = Scenario.from_dataframe(design, rng=gen, replications=2)
    assert [run.seed_sequence.spawn_key for run in runs_gen_rep] == [
        (0,),
        (1,),
        (0,),
        (1,),
    ]
    assert all(
        isinstance(run.rng.bit_generator, np.random.Philox) for run in runs_gen_rep
    )
    assert runs_gen_rep[0].rng.random() == runs_gen_rep[2].rng.random()
    assert runs_gen_rep[1].rng.random() == runs_gen_rep[3].rng.random()
    assert gen.bit_generator.seed_seq.n_children_spawned == 0

    bg = np.random.PCG64(42)
    runs_bg_rep = Scenario.from_dataframe(design, rng=bg, replications=2)
    assert [run.seed_sequence.spawn_key for run in runs_bg_rep] == [
        (0,),
        (1,),
        (0,),
        (1,),
    ]
    assert bg.seed_seq.n_children_spawned == 0

    # Without replications, each Scenario also gets an independent copy of Generator
    shared_gen = np.random.default_rng(42)
    runs_gen = Scenario.from_dataframe(design, rng=shared_gen)
    assert runs_gen[0].rng is not shared_gen
    assert runs_gen[1].rng is not shared_gen
    assert runs_gen[0].rng is not runs_gen[1].rng
    assert runs_gen[0].rng.random() == runs_gen[1].rng.random()
    assert shared_gen.random() == np.random.default_rng(42).random()


def test_rescale_basic():
    """Test basic rescaling from unit interval to parameter ranges."""
    samples = np.array([[0.0, 0.5, 1.0], [0.25, 0.75, 0.5]])

    ranges = np.array([[0, 10], [10, 20], [-1, 1]])

    scaled = rescale_samples(samples, ranges)

    expected = np.array([[0, 15, 1], [2.5, 17.5, 0]])

    assert np.allclose(scaled, expected)


def test_rescale_shape_preserved():
    """Rescaling should preserve the (n, d) shape of samples."""
    samples = np.random.random((50, 4))
    ranges = np.array([[0, 1], [10, 20], [-5, 5], [100, 200]])

    scaled = rescale_samples(samples, ranges)

    assert scaled.shape == samples.shape


def test_rescale_negative_ranges():
    """Rescale should correctly handle negative parameter ranges."""
    samples = np.array([[0.0, 1.0], [0.5, 0.25]])

    ranges = np.array([[-10, -2], [-5, 5]])

    scaled = rescale_samples(samples, ranges)

    expected = np.array([[-10, 5], [-6, -2.5]])

    assert np.allclose(scaled, expected)


def test_rescale_single_dimension():
    """Rescale should work for a single parameter dimension."""
    samples = np.array([[0.0], [0.5], [1.0]])
    ranges = np.array([[10, 20]])

    scaled = rescale_samples(samples, ranges)

    expected = np.array([[10], [15], [20]])

    assert np.allclose(scaled, expected)


def test_rescale_dimension_mismatch():
    """Rescale should raise error if dimensions do not match."""
    samples = np.random.random((10, 3))
    ranges = np.array([[0, 1], [10, 20]])  # only 2 ranges

    with pytest.raises(ValueError):
        rescale_samples(samples, ranges)


def test_rescale_large_sample():
    """Rescale should work correctly for larger experiment matrices."""
    samples = np.random.random((1000, 5))
    ranges = np.array(
        [
            [0, 10],
            [10, 20],
            [-5, 5],
            [100, 200],
            [0, 1],
        ]
    )

    scaled = rescale_samples(samples, ranges)

    assert scaled.shape == samples.shape
    assert np.all(scaled[:, 0] >= 0)
    assert np.all(scaled[:, 0] <= 10)


def test_rescale_bounds_mapping():
    """0 should map to min and 1 should map to max of each range."""
    samples = np.array([[0.0, 1.0]])
    ranges = np.array([[5, 10], [-2, 2]])

    scaled = rescale_samples(samples, ranges)

    expected = np.array([[5, 2]])
    assert np.allclose(scaled, expected)


def test_rescale_inplace():
    """Check that inplace=True modifies the original array."""
    samples = np.array([[0.0, 1.0]])
    ranges = np.array([[0, 10], [0, 10]])

    rescale_samples(samples, ranges, inplace=True)

    assert np.allclose(samples, np.array([[0, 10]]))


def test_from_ndarray_returns_subclass():
    """from_ndarray called on a subclass should return instances of that subclass."""

    class MyScenario(Scenario):
        x: float = 0.5

    samples = np.array([[0.1], [0.2]])
    scenarios = MyScenario.from_ndarray(samples, ["x"], rng=42)

    assert isinstance(scenarios[0], MyScenario)


@pytest.mark.parametrize(
    "batch_sizes", [(2, 2), (1, 0, 3), (0, 4), (4,), (np.int64(2), np.int64(2))]
)
def test_spawn_replications_continues_ids(batch_sizes):
    """Splitting a batch preserves ids, parameters and random streams."""

    class ParameterScenario(Scenario):
        density: float = 0.8

    parent = ParameterScenario(rng=42, scenario_id=10)
    children = [child for n in batch_sizes for child in parent.spawn_replications(n)]
    expected = ParameterScenario(rng=42, scenario_id=10).spawn_replications(4)

    assert [child.replication_id for child in children] == list(range(4))
    assert all(type(child.replication_id) is int for child in children)
    for child, control in zip(children, expected):
        assert isinstance(child, ParameterScenario)
        assert child.scenario_id == 10
        assert child.density == 0.8
        assert child.seed_sequence.spawn_key == control.seed_sequence.spawn_key
        assert child.rng.random() == control.rng.random()
        assert dict(child) == {"density": 0.8}
        assert len(child) == 1
        assert "_replications_spawned" not in child.to_dict()["parameters"]
    assert dict(parent) == {"density": 0.8}
    with pytest.raises(TypeError, match="frozen"):
        parent._replications_spawned = 0


def test_spawn_replications_independent_parents():
    """Each parent starts its own replication count at zero."""
    first = Scenario(rng=42)
    second = Scenario(rng=43)
    first.spawn_replications(3)
    assert [s.replication_id for s in second.spawn_replications(2)] == [0, 1]
    assert [s.replication_id for s in first.spawn_replications(2)] == [3, 4]


def test_spawn_replications_invalid_count():
    """Invalid counts are rejected by NumPy without using up ids or seeds."""
    parent = Scenario(rng=42)
    # NumPy raises ValueError for a negative count from 2.5 and OverflowError before
    with pytest.raises((ValueError, OverflowError)):
        parent.spawn_replications(-1)
    with pytest.raises(TypeError):
        parent.spawn_replications(1.5)
    children = parent.spawn_replications(2)
    assert [child.replication_id for child in children] == [0, 1]
    assert [child.seed_sequence.spawn_key for child in children] == [(0,), (1,)]
    # NumPy integers are accepted
    assert len(parent.spawn_replications(np.int64(2))) == 2


def test_spawn_replications_after_pickle():
    """A restored parent continues both replication ids and child seeds."""
    seed = np.random.SeedSequence(42)
    seed.spawn(3)
    parent = Scenario(rng=seed, scenario_id=10, density=0.8)
    parent.spawn_replications(2)
    restored = pickle.loads(pickle.dumps(parent))  # noqa: S301
    actual = restored.spawn_replications(2)
    expected = parent.spawn_replications(2)
    assert [child.replication_id for child in actual] == [2, 3]
    for child, control in zip(actual, expected):
        assert child.seed_sequence.spawn_key == control.seed_sequence.spawn_key
        assert child.rng.random() == control.rng.random()
        assert dict(child) == {"density": 0.8}


@pytest.mark.parametrize(
    "algorithm",
    [
        np.random.PCG64,
        np.random.Philox,
        np.random.MT19937,
        np.random.SFC64,
        np.random.PCG64DXSM,
    ],
)
def test_spawn_replications_preserves_rng_algorithm(algorithm):
    """Replications preserve the selected algorithm and derived streams."""
    parent = Scenario(
        rng=np.random.Generator(algorithm(42)),
        scenario_id=10,
        density=0.8,
    )

    children = parent.spawn_replications(2)
    children += parent.spawn_replications(2)

    expected_seeds = np.random.SeedSequence(42).spawn(4)

    assert [child.replication_id for child in children] == list(range(4))
    assert parent.seed_sequence.n_children_spawned == 4

    for child, seed in zip(children, expected_seeds):
        assert type(child.rng.bit_generator) is algorithm
        assert child.seed_sequence.spawn_key == seed.spawn_key
        assert child.scenario_id == parent.scenario_id
        assert dict(child) == dict(parent)

        expected_rng = np.random.Generator(algorithm(seed))
        model = Model(scenario=child)

        np.testing.assert_array_equal(
            model.rng.random(10),
            expected_rng.random(10),
        )

    np.testing.assert_array_equal(
        parent.rng.random(10),
        np.random.Generator(algorithm(42)).random(10),
    )


def test_scenario_inherited_defaults():
    """Resolve inherited parameters using normal Python attribute lookup."""

    class BaseScenario(Scenario):
        speed: float = 1.0
        population: int = 100

    class FastScenario(BaseScenario):
        speed = 5.0

    class FasterScenario(FastScenario):
        speed = 10.0

    assert BaseScenario(rng=42).speed == 1.0
    assert FastScenario(rng=42).speed == 5.0
    assert FasterScenario(rng=42).speed == 10.0
    assert FastScenario(rng=42).population == 100
    assert FastScenario(rng=42, speed=3.0).speed == 3.0

    scenario = FastScenario(rng=42)
    assert dict(scenario) == {"speed": 5.0, "population": 100}
    assert all(s.speed == 5.0 for s in scenario.spawn_replications(3))


def test_scenario_defaults_follow_mro():
    """Resolve overlapping inherited defaults according to the MRO."""

    class LeftScenario(Scenario):
        speed: float = 2.0

    class RightScenario(Scenario):
        speed: float = 3.0

    class CombinedScenario(LeftScenario, RightScenario):
        pass

    assert CombinedScenario(rng=42).speed == 2.0


def test_scenario_is_a_dataclass():
    """The type hints of a subclass declare its parameters."""

    class City(Scenario):
        people: int
        tax: float = 0.2
        max_tax: ClassVar[float] = 1.0

    scenario = City(rng=42, people=10)

    assert dataclasses.is_dataclass(City)
    assert [f.name for f in dataclasses.fields(City)] == ["people", "tax"]
    assert dict(scenario) == {"people": 10, "tax": 0.2}
    assert scenario.max_tax == 1.0
    assert scenario.to_dict()["parameters"] == {"people": 10, "tax": 0.2}


def test_scenario_missing_parameter():
    """A parameter without a default has to be given."""

    class City(Scenario):
        people: int
        size: int
        tax: float = 0.2

    with pytest.raises(TypeError, match=r"City needs a value for 'people', 'size'"):
        City(rng=42)


def test_scenario_unknown_parameter():
    """A subclass with parameters doesn't accept others, a plain Scenario does."""

    class City(Scenario):
        people: int = 10
        tax: float = 0.2

    class Empty(Scenario):
        pass

    with pytest.raises(
        TypeError, match=r"no parameter 'peple'. Its parameters are 'people', 'tax'"
    ):
        City(rng=42, peple=20)
    with pytest.raises(TypeError, match=r"no parameter 'note'"):
        City.from_dataframe(pd.DataFrame({"people": [1], "note": ["x"]}))

    assert dict(Scenario(rng=42, density=0.8)) == {"density": 0.8}
    assert dict(Empty(rng=42, density=0.8)) == {"density": 0.8}


def test_scenario_default_that_can_change():
    """Scenarios don't share a list, so it needs a default_factory."""

    class City(Scenario):
        roads: list = dataclasses.field(default_factory=list)

    first, second = City(rng=42), City(rng=42)
    first.roads.append("A1")
    assert second.roads == []

    with pytest.raises(ValueError, match="use default_factory"):

        class Village(Scenario):
            roads: list = []  # noqa: RUF012


def test_scenario_post_init_checks_values():
    """It is called for a new scenario and its replications, but not when loading."""
    checked = []

    class City(Scenario):
        size: int = 10

        def __post_init__(self):
            if self.size < 1:
                raise ValueError("size must be positive")
            checked.append(self.replication_id)

    scenario = City(rng=42, size=3)
    City.from_dict(scenario.to_dict())
    scenario.spawn_replications(2)
    assert checked == [-1, 0, 1]

    with pytest.raises(ValueError, match="size must be positive"):
        City(rng=42, size=0)


@pytest.mark.parametrize("name", ["tax", "tax_rate"])
def test_scenario_post_init_cannot_set_values(name):
    """The scenario is frozen, so replications always have the same parameters."""

    class City(Scenario):
        tax: float = 20

        def __post_init__(self):
            setattr(self, name, self.tax / 100)

    with pytest.raises(TypeError, match=f"cannot set '{name}'.*use a property"):
        City(rng=42)


@pytest.mark.parametrize("declares_parameter", [True, False])
@pytest.mark.parametrize("kind", [property, functools.cached_property])
def test_scenario_property_is_no_parameter(kind, declares_parameter):
    """A value that follows from the parameters is computed and not saved."""

    class City(Scenario):
        if declares_parameter:
            size: int = 10

        @kind
        def area(self):
            return self.size**2

    scenario = City(rng=42, size=3)
    assert scenario.area == 9
    assert dict(scenario) == {"size": 3}
    assert len(scenario) == 1
    assert scenario.to_dict()["parameters"] == {"size": 3}
    assert "area" not in repr(scenario)

    copies = [
        copy.deepcopy(scenario),
        City(rng=42, **dict(scenario)),
        City.from_dict(scenario.to_dict()),
        *scenario.spawn_replications(2),
    ]
    for item in copies:
        assert item.area == 9
        assert dict(item) == {"size": 3}


def test_scenario_field_without_init():
    """It is saved with the others, but you can't give another value."""

    class City(Scenario):
        size: int = 10
        version: int = dataclasses.field(default=1, init=False)

    scenario = City(rng=42, size=3)
    for item in (scenario, City.from_dict(scenario.to_dict())):
        assert dict(item) == {"size": 3, "version": 1}
    with pytest.raises(TypeError, match="no parameter 'version'"):
        City(rng=42, version=2)


def test_scenario_replications_keep_a_field_without_init():
    """They share the value of their parent, so its factory isn't called again."""
    made = itertools.count(1)
    checked = []

    class City(Scenario):
        size: int = 10
        version: int = dataclasses.field(default_factory=lambda: next(made), init=False)
        tax: float = 0.2

        def __post_init__(self):
            checked.append(self.version)

    parent = City(rng=42, size=3)
    replications = parent.spawn_replications(2)

    expected = [("size", 3), ("version", 1), ("tax", 0.2)]
    assert [list(item) for item in (parent, *replications)] == [expected] * 3
    assert checked == [1, 1, 1]
    assert next(made) == 2  # only called for the parent
    with pytest.raises(TypeError, match="no parameter 'version'"):
        City(rng=42, version=2)


@pytest.mark.parametrize("name", ["rng", "seed", "scenario_id", "seed_sequence"])
@pytest.mark.parametrize("hint", [True, False])
def test_scenario_reserved_names(name, hint):
    """A subclass can't replace what Mesa uses, or have a seed that does nothing."""
    body = {name: 42, "__annotations__": {name: int} if hint else {}}
    with pytest.raises(TypeError, match=f"City can't have an attribute '{name}'"):
        type("City", (Scenario,), body)

    parent = type("Parent", (), body)
    if hint:
        with pytest.raises(TypeError, match=f"City can't have an attribute '{name}'"):
            type("City", (parent, Scenario), {})


def test_scenario_seed_is_no_parameter():
    """It would be ignored, so the error says to use rng."""

    class City(Scenario):
        people: int = 10

    for scenario_class in (Scenario, City):
        with pytest.raises(TypeError, match=r"no parameter 'seed'. Use rng"):
            scenario_class(seed=42)

    data = Scenario(rng=42).to_dict()
    data["parameters"]["seed"] = 1
    assert dict(Scenario.from_dict(data)) == {"seed": 1}


def test_scenario_with_dataclass_decorator():
    """The decorator would replace __init__, so the error says to remove it."""

    @dataclasses.dataclass(kw_only=True)
    class City(Scenario):
        people: int = 10

    class Town(City):
        pass

    for scenario_class in (City, Town):
        with pytest.raises(TypeError, match="City has the @dataclass decorator"):
            scenario_class(rng=42)

    @dataclasses.dataclass
    class Moving:
        speed: float = 1.0

    class Fast(Moving, Scenario):
        pass

    with pytest.raises(TypeError, match="Moving has the @dataclass decorator"):
        Fast(rng=42)


def test_scenario_loads_a_removed_parameter():
    """A saved scenario keeps a value that its class doesn't declare anymore."""

    class City(Scenario):
        people: int = 10

    data = City(rng=42, people=20).to_dict()
    data["parameters"]["removed"] = 1

    restored = City.from_dict(data)
    assert dict(restored) == {"people": 20, "removed": 1}
    assert dict(restored.spawn_replications(1)[0]) == {"people": 20, "removed": 1}


def test_scenario_loads_without_checking():
    """What was saved is a record, so later rules of the class don't apply to it."""

    class Old(Scenario):
        people: int = 10

    class City(Scenario):
        people: int = 10
        roads: int
        tax: float = 0.2

        def __post_init__(self):
            if self.people < 1:
                raise ValueError("people must be positive")

    old = Old(rng=42, people=0)
    old.spawn_replications(2)
    old.rng.random()
    restored = City.from_dict(json.loads(json.dumps(old.to_dict())))

    assert type(restored) is City
    assert dict(restored) == {"people": 0}
    assert restored.to_dict() == old.to_dict()
    assert restored.rng.random() == old.rng.random()
    with pytest.raises(TypeError, match="frozen"):
        restored.people = 1
    # A replication is a new scenario, so it has to follow the rules
    with pytest.raises(TypeError, match="needs a value for 'roads'"):
        restored.spawn_replications(1)


def test_scenario_new_default_without_type_hint():
    """An inherited parameter or constant can get another value without a type hint."""

    class Base(Scenario):
        speed: float = 1.0
        roads: list = dataclasses.field(default_factory=list)
        limit: ClassVar[int] = 5

    class Fast(Base):
        speed = 5.0
        limit = 6

    class Slow(Base):
        """Doesn't change anything."""

    class Both(Slow, Fast):
        """Inherits Base through two parents, so Fast.speed counts, as in Python."""

    for scenario_class in (Fast, Both):
        scenario = scenario_class(rng=42)
        assert dict(scenario) == {"speed": 5.0, "roads": []}
        assert dataclasses.fields(scenario_class)[0].default == 5.0
        assert scenario.limit == 6


def test_scenario_warns_for_attributes_that_are_no_parameters():
    """It is an easy mistake to forget the type hint, and the value isn't saved."""
    with pytest.warns(UserWarning, match=r"City.tax has no type hint.*tax: float") as w:

        class City(Scenario):
            people: int = 10
            tax = 0.2
            limit: ClassVar[int] = 5
            _note = "private"

            class Zone:
                """A nested class."""

            def method(self):
                """Do nothing."""

            @functools.cached_property
            def double(self):
                return 2 * self.people

    assert len(w) == 1
    assert w[0].filename == __file__
    assert dict(City(rng=42)) == {"people": 10}
    assert City(rng=42).double == 20


def test_scenario_with_a_parent_that_is_no_scenario():
    """Its type hints declare parameters as well."""

    class Moving:
        speed: float = 1.0
        limit: ClassVar[int] = 5
        size: int

    class City(Moving, Scenario):
        people: int = 10

    class Fast(City):
        speed = 5.0

    assert dict(City(rng=42, size=1)) == {"speed": 1.0, "size": 1, "people": 10}
    assert dict(Fast(rng=42, size=1)) == {"speed": 5.0, "size": 1, "people": 10}
    with pytest.raises(TypeError, match="needs a value for 'size'"):
        City(rng=42)


def test_scenario_signature():
    """It shows the parameters of the class instead of ``**kwargs``."""

    class City(Scenario):
        people: int
        tax: float = 0.2
        limit: ClassVar[int] = 5
        roads: list = dataclasses.field(default_factory=list)
        version: int = dataclasses.field(default=1, init=False)

    class Town(City):
        tax = 0.5

    class Plain(Scenario):
        pass

    class Own(Scenario):
        people: int = 10

        def __init__(self, people, **kwargs):
            super().__init__(people=people, **kwargs)

    ids = ["rng", "scenario_id", "replication_id"]
    for scenario_class in (Scenario, Plain):
        assert list(inspect.signature(scenario_class).parameters) == [*ids, "kwargs"]
    assert str(inspect.signature(Own)) == "(people, **kwargs)"
    assert Own(people=5).people == 5

    for scenario_class, tax in ((City, 0.2), (Town, 0.5)):
        signature = inspect.signature(scenario_class)
        assert list(signature.parameters) == [*ids, "people", "tax", "roads"]
        assert signature.parameters["people"].default is inspect.Parameter.empty
        assert signature.parameters["people"].annotation is int
        assert signature.parameters["tax"].default == tax
        assert "roads: list = <factory>" in str(signature)


def test_scenario_docstring_shows_the_signature():
    """As in a dataclass, but only for a class without a docstring of its own."""

    class City(Scenario):
        people: int = 10

    class Town(City):
        houses: int = 5

    class Documented(City):
        """A city with a docstring."""

    for scenario_class in (City, Town):
        signature = inspect.signature(scenario_class)
        assert scenario_class.__doc__ == f"{scenario_class.__name__}{signature}"
    assert "people: int = 10, houses: int = 5" in Town.__doc__
    assert Documented.__doc__ == "A city with a docstring."


def test_scenario_signature_of_decorated_init():
    """All arguments stay if a decorator hides those of ``__init__``."""

    def decorate(function):
        def wrapper(*args, **kwargs):
            return function(*args, **kwargs)

        return wrapper

    class City(Scenario):
        people: int = 1

        @decorate
        def __init__(self, people, **kwargs):
            super().__init__(people=people, **kwargs)

    assert str(inspect.signature(City)) == "(*args, **kwargs)"
    assert City(5).people == 5


@pytest.mark.skipif(sys.version_info < (3, 14), reason="Python evaluates the hint")
def test_scenario_signature_unavailable_type_hint():
    """A type hint in ``__init__`` can refer to the class itself."""

    class City(Scenario):
        people: int = 1

        def __init__(self, parent: City | None = None, **kwargs):  # noqa: F821
            super().__init__(**kwargs)

    assert list(inspect.signature(City).parameters) == ["parent", "kwargs"]


def test_scenario_repr():
    """It shows the ids and the parameters."""

    class City(Scenario):
        people: int = 10

    assert (
        repr(City(rng=42, scenario_id=3))
        == "City(scenario_id=3, replication_id=-1, people=10)"
    )
