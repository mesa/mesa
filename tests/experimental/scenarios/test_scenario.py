"""Tests for the Scenario class and the rescale_samples utility."""

import copy
import pickle
from threading import Lock
from typing import ClassVar

import numpy as np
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


def test_scenario_mutable_defaults_are_independent_per_instance():
    """Mutable nested class defaults do not leak between scenarios."""

    class MyScenario(Scenario):
        options: ClassVar[dict] = {"nested": {"values": []}}
        labels: ClassVar[list] = ["base"]
        weights: ClassVar[np.ndarray] = np.array([1.0, 2.0])

    first = MyScenario(rng=42)
    second = MyScenario(rng=43)

    first.options["nested"]["values"].append("first")
    first.labels.append("first")
    first.weights[0] = 99.0

    assert second.options == {"nested": {"values": []}}
    assert second.labels == ["base"]
    assert isinstance(second.weights, np.ndarray)
    np.testing.assert_array_equal(second.weights, [1.0, 2.0])
    assert MyScenario.options == {"nested": {"values": []}}
    assert MyScenario.labels == ["base"]
    np.testing.assert_array_equal(MyScenario.weights, [1.0, 2.0])

    explicit_first = MyScenario(rng=44, options={"nested": {"values": []}})
    explicit_second = MyScenario(rng=45, options={"nested": {"values": []}})
    explicit_first.options["nested"]["values"].append("explicit-first")
    assert explicit_second.options == {"nested": {"values": []}}


def test_scenario_noncopyable_defaults_and_overrides():
    """Non-copyable defaults are preserved unless an explicit value overrides them."""
    lock = Lock()

    class LockScenario(Scenario):
        resource: ClassVar[object] = lock
        options: ClassVar[dict] = {"resource": lock, "nested": {"values": []}}

    first = LockScenario(rng=42)
    second = LockScenario(rng=43)
    assert first.resource is lock
    assert first.options["resource"] is lock

    first.options["nested"]["values"].append("first")
    assert second.options["nested"]["values"] == []

    replacement = object()
    overridden = LockScenario(rng=44, resource=replacement)
    assert overridden.resource is replacement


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


def test_spawn_replications_preserves_noncopyable_parameter_identity():
    """Replications retain custom parameter objects and isolate containers."""
    lock = Lock()
    caller_options = {"nested": {"values": []}}
    scenario = Scenario(rng=42, resource=lock, options=caller_options)

    assert scenario.resource is lock
    assert scenario.options is caller_options

    first, second = scenario.spawn_replications(2)
    assert first.resource is lock
    assert second.resource is lock
    assert first.options is not caller_options
    assert first.options is not second.options

    first.options["nested"]["values"].append("first")
    assert scenario.options["nested"]["values"] == []
    assert second.options["nested"]["values"] == []


def test_spawned_scenarios_have_independent_mutable_parameters():
    """Replications and restored copies do not share nested parameters."""

    class MutableScenario(Scenario):
        parameters: ClassVar[dict] = {"nested": {"values": []}}

    base = MutableScenario(rng=42, scenario_id=3)
    replicas = base.spawn_replications(2)
    replicas[0].parameters["nested"]["values"].append("replica-0")
    assert replicas[1].parameters == {"nested": {"values": []}}
    assert base.parameters == {"nested": {"values": []}}

    restored_replicas = copy.deepcopy(replicas)
    restored_replicas[0].parameters["nested"]["values"].append("restored-0")
    assert restored_replicas[1].parameters == {"nested": {"values": []}}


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
    """Rejected batch sizes do not consume replication ids or seeds."""
    parent = Scenario(rng=42)
    parent.spawn_replications(2)
    for n, error in [(-1, ValueError), (1.5, TypeError)]:
        with pytest.raises(error):
            parent.spawn_replications(n)
    child = parent.spawn_replications(1)[0]
    assert child.replication_id == 2
    assert child.seed_sequence.spawn_key == (2,)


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
