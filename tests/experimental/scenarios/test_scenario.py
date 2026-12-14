"""Tests for the Scenario class and the rescale_samples utility."""

import copy
import pickle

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
    assert d["a"] == 1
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

    # When no scenario is passed, the auto-created scenario shares the model's Generator
    model = Model()
    assert model.scenario.rng is model.rng

    # Passing a pre-built Generator is forwarded as-is
    gen = np.random.default_rng(42)
    scenario = Scenario(rng=gen)
    model = Model(scenario=scenario)
    assert model.rng is gen

    # test we can correctly rebuild seed sequence from the to_dict information.
    scenario = Scenario(rng=42, scenario_id=3)
    d = scenario.to_dict()

    rebuilt = np.random.SeedSequence(
        d["seed_sequence_entropy"], spawn_key=d["seed_sequence_spawn_key"]
    )
    bg_cls = getattr(np.random, d["generator_class"])
    rebuilt_rng = np.random.Generator(bg_cls(rebuilt))

    assert [scenario.rng.random() for _ in range(5)] == [
        rebuilt_rng.random() for _ in range(5)
    ]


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
            assert restored_model.scenario.rng is restored_model.rng
            assert (
                restored_model.scenario.seed_sequence
                is restored_model.rng.bit_generator.seed_seq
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


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize(
    "dtype, lower, upper",
    [
        (np.int8, -100, 100),
        (np.int16, -30000, 30000),
        (np.int32, -2000000000, 2000000000),
        (np.int64, -(2**62), 2**62),
    ],
)
def test_rescale_integer_overflow(inplace, dtype, lower, upper):
    """Integer ranges should not overflow during rescaling."""
    samples = np.array([[0.0], [0.5], [1.0]])
    ranges = np.array([[lower, upper]], dtype=dtype)

    scaled = rescale_samples(samples, ranges, inplace=inplace)

    expected = np.array([[lower], [0.0], [upper]])
    np.testing.assert_allclose(scaled, expected)


@pytest.mark.parametrize("inplace", [False, True])
def test_rescale_integer_overflow_mixed_ranges(inplace):
    """Handle overflowing and normal ranges together."""
    samples = np.array([[0.0, 0.5], [1.0, 1.0]])
    ranges = np.array([[-100, 100], [10, 20]], dtype=np.int8)

    scaled = rescale_samples(samples, ranges, inplace=inplace)

    np.testing.assert_array_equal(scaled, [[-100.0, 15.0], [100.0, 20.0]])


def test_rescale_integer_overflow_inplace_samples():
    """Preserve in-place rescaling for integer samples."""
    samples = np.array([[0], [1]], dtype=np.int64)
    ranges = np.array([[-100, 100]], dtype=np.int8)

    scaled = rescale_samples(samples, ranges, inplace=True)

    assert scaled is samples
    np.testing.assert_array_equal(samples, [[-100], [100]])


@pytest.mark.parametrize("inplace", [False, True])
def test_rescale_integer_overflow_endpoint(inplace):
    """Preserve endpoints for extreme int64 ranges."""
    samples = np.array([[0.0], [1.0]])
    ranges = np.array([[-(2**63), 1]], dtype=np.int64)

    scaled = rescale_samples(samples, ranges, inplace=inplace)

    np.testing.assert_array_equal(scaled, [[-float(2**63)], [1.0]])


@pytest.mark.parametrize("inplace", [False, True])
def test_rescale_integer_overflow_preserves_other_ranges(inplace):
    """Overflowing ranges should not affect other parameter columns."""
    samples = np.array([[0.1, 0.1], [0.5, 0.1]], dtype=np.float32)
    ranges = np.array([[-(2**62), 2**62], [1, 1]], dtype=np.int64)

    scaled = rescale_samples(samples, ranges, inplace=inplace)

    np.testing.assert_array_equal(scaled[:, 1], [1.0, 1.0])

    if inplace:
        assert scaled is samples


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
        assert "_replications_spawned" not in child.to_dict()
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
