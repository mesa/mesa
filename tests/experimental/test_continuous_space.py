"""Tests for continuous space."""

import copy
import pickle
from unittest.mock import patch

import numpy as np
import pytest

from mesa import Agent, Model
from mesa.experimental.continuous_space import ContinuousSpace, ContinuousSpaceAgent


def test_continuous_space():
    """Test ContinuousSpace class."""
    model = Model(rng=42)

    dimensions = np.asarray([[0, 1], [-1, 0]])
    space = ContinuousSpace(dimensions, torus=False, random=model.random)

    # check some default fields
    assert space.ndims == 2
    assert np.all(space.size == [1, 1])
    assert np.all(space.center == [0.5, -0.5])
    assert len(space.agents) == 0

    # check in_bounds
    assert space.in_bounds(np.array([0.5, -0.5]))
    assert not space.in_bounds(np.array([-0.5, -0.5]))
    assert not space.in_bounds(np.array([1.5, -0.5]))
    assert not space.in_bounds(np.array([0.5, 0.5]))
    assert not space.in_bounds(np.array([0.5, -1.5]))

    # check torus correction
    space = ContinuousSpace(dimensions, torus=True, random=model.random)
    assert np.all(space.torus_correct([-0.5, 0.5]) == [0.5, -0.5])
    assert np.all(space.torus_correct([0.5, -0.5]) == [0.5, -0.5])
    assert np.all(space.torus_correct([0.5, -0.5]) == [0.5, -0.5])
    assert np.all(space.torus_correct([1.5, -0.5]) == [0.5, -0.5])
    assert np.all(space.torus_correct([0.5, -1.5]) == [0.5, -0.5])

    # check 3d
    dimensions = np.asarray([[0, 2], [-2, 0], [-2, 2]])
    space = ContinuousSpace(dimensions, torus=False, random=model.random)

    # check some default fields
    assert space.ndims == 3
    assert np.all(space.size == [2, 2, 4])
    assert np.all(space.center == [1, -1, 0])

    # check in_bounds
    assert space.in_bounds(np.array([1, -1, 0]))
    assert not space.in_bounds(np.array([-0.5, -1, 0]))
    assert not space.in_bounds(np.array([2.5, -1, 0]))
    assert not space.in_bounds(np.array([1, 0.5, 0]))
    assert not space.in_bounds(np.array([1, -2.5, 0]))
    assert not space.in_bounds(np.array([1, -1, -3]))
    assert not space.in_bounds(np.array([1, -1, 3]))
    assert not space.in_bounds(np.array([-0.5, -1, 3]))
    assert not space.in_bounds(np.array([1, 0.5, 3]))


@pytest.mark.parametrize("torus", [False, True], ids=["bounded", "torus"])
@pytest.mark.parametrize(
    "dimensions",
    [
        [[10, 0], [0, 10]],
        [[0, 10], [10, 0]],
        [[5, 5], [0, 10]],
        [[0, 10], [5, 5]],
        [[0, 0], [0, 0]],
        [[np.nan, 10], [0, 10]],
        [[0, 10], [0, np.nan]],
    ],
    ids=[
        "reversed-x",
        "reversed-y",
        "zero-width-x",
        "zero-width-y",
        "zero-size",
        "nan-lower",
        "nan-upper",
    ],
)
def test_continuous_space_rejects_invalid_dimensions(dimensions, torus):
    """Each lower bound must be less than its upper bound (#4661)."""
    with pytest.raises(ValueError, match="lower bound must be less than"):
        ContinuousSpace(dimensions, torus=torus, random=Model(rng=42).random)


def test_continuous_space_infinite_bounds_require_no_torus():
    """A torus needs finite bounds; infinite bounds stay valid without wrapping (#5064)."""
    random = Model(rng=42).random
    with pytest.raises(ValueError, match="finite bounds"):
        ContinuousSpace([[0, np.inf], [0, 10]], torus=True, random=random)

    ContinuousSpace([[0, np.inf], [0, 10]], torus=False, random=random)


@pytest.mark.parametrize(
    "dimensions",
    [
        10,
        [0, 10],
        [[0], [10]],
        [[0, 10, 20], [0, 10, 20]],
        [[[0, 10]]],
        np.empty((0, 2)),
    ],
    ids=["0d", "1d", "one-column", "three-columns", "3d", "empty"],
)
def test_continuous_space_rejects_invalid_dimensions_shape(dimensions):
    """Dimensions must be a non-empty 2D array of shape (n_dims, 2)."""
    with pytest.raises(ValueError, match=r"shape \(n_dims, 2\)"):
        ContinuousSpace(dimensions, random=Model(rng=42).random)


def test_continuous_space_copies_dimensions():
    """Translating the input bounds for another tile leaves the first space unchanged."""
    model = Model(rng=42)
    dimensions = np.array([[0, 10], [0, 10]], dtype=np.float64)
    space = ContinuousSpace(dimensions, torus=True, random=model.random)
    ContinuousSpaceAgent(model, space, position=[1, 5])

    dimensions[0] += 10

    assert space.dimensions.tolist() == [[0, 10], [0, 10]]
    assert (space.x_min, space.x_max) == (0, 10)
    assert space.in_bounds(np.array([1, 5]))
    assert space.in_bounds(np.array([[1, 5], [9, 5]]))
    assert space.torus_correct([29, 5]).tolist() == [9, 5]
    _, distances = space.calculate_distances([29, 5])
    assert distances.tolist() == [2]


def test_continuous_space_dimensions_are_read_only():
    """Mutating geometry arrays directly is blocked so bounds cannot desync."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=False, random=model.random)

    for obj in (
        space,
        pickle.loads(pickle.dumps(space)),  # noqa: S301
        copy.deepcopy(space),
    ):
        for name, index, value in (
            ("dimensions", (0, 1), 20.0),
            ("size", 0, 5.0),
            ("center", 0, 999.0),
        ):
            array = getattr(obj, name)
            assert not array.flags.writeable
            with pytest.raises(ValueError, match="read-only"):
                array[index] = value


def test_agent_positions_is_read_only():
    """You can't skip the bounds check by writing to the array."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    agent = ContinuousSpaceAgent(model, space, position=[1, 1])

    with pytest.raises(ValueError, match="read-only"):
        space.agent_positions[0] = [99, np.nan]

    agent.position = [2, 2]
    assert space.agent_positions.tolist() == [[2, 2]]


def test_continuous_agent():
    """Agents keep their own position while others are added and removed."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 1], [0, 1]], torus=False, random=model.random)
    positions = {}
    for n in range(1, 111):  # more than the initial capacity
        position = [model.random.random(), model.random.random()]
        positions[ContinuousSpaceAgent(model, space, position=position)] = position
        assert space.agent_positions.shape == (n, 2)

    while positions:
        for agent, position in positions.items():
            np.testing.assert_array_equal(agent.position, position)
            np.testing.assert_array_equal(
                space.agent_positions[agent._mesa_index], position
            )
        agent = next(iter(positions))
        agent.remove()
        del positions[agent]
        assert space.agent_positions.shape == (len(positions), 2)

    with pytest.raises(ValueError):
        ContinuousSpaceAgent(model, space, position=[1.1, 1.1])
    assert len(space.active_agents) == 0
    assert len(model.agents) == 0


@pytest.mark.parametrize(
    ("torus", "point", "expected"),
    [
        (False, [0.1, 0.9], 0.8),
        (False, [0.9, 0.1], 0.8),
        (True, [0.1, 0.9], 0.2),
        (True, [0.9, 0.1], 0.2),
        (True, [0.9, 0.9], 0.2 * 2**0.5),
    ],
)
def test_calculate_distances(torus, point, expected):
    """On a torus the distance goes over the edge when that is shorter."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 1], [0, 1]], torus=torus, random=model.random)
    agent = ContinuousSpaceAgent(model, space, position=[0.1, 0.1])
    for agents in (None, [agent]):
        found, distances = space.calculate_distances(point, agents=agents)
        np.testing.assert_allclose(distances, [expected])
        assert list(found) == [agent]


def test_agent_position_invalid_dimensions():
    """Verify that setting an agent's position with mismatched dimensions raises a ValueError.

    Initializes a 2D ContinuousSpace and assigns a 1D NumPy array to the
    ContinuousSpaceAgent's position attribute. Confirms that the dimension
    mismatch triggers a ValueError.
    """
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)

    with pytest.raises(ValueError):
        ContinuousSpaceAgent(model, space, position=np.array([5.0]))
    assert len(space.active_agents) == 0

    agent = ContinuousSpaceAgent(model, space, position=[5.0, 5.0])
    with pytest.raises(ValueError):
        agent.position = np.array([5.0])


@pytest.mark.parametrize("torus", [False, True])
@pytest.mark.parametrize(
    "bad_point",
    [
        [2.0],
        [2.0, 4.0, 6.0],
        2.0,
        np.array([[2.0], [4.0]]),
        np.array([[2.0, 4.0]]),
    ],
)
def test_continuous_space_queries_reject_wrong_point_shape(torus, bad_point):
    """Distance, difference vector, and neighborhood queries reject wrong-shaped points."""
    model = Model(rng=1)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)
    ContinuousSpaceAgent(model, space, position=[2.0, 4.0])

    with pytest.raises(ValueError):
        space.calculate_distances(bad_point)
    with pytest.raises(ValueError):
        space.calculate_difference_vector(bad_point)
    with pytest.raises(ValueError):
        space.get_agents_in_radius(bad_point, radius=2.0)
    with pytest.raises(ValueError):
        space.get_k_nearest_agents(bad_point, k=1)


def test_in_bounds_edges_and_dimensions():
    """in_bounds includes the edges, rejects NaN, and needs one value per dimension."""
    space = ContinuousSpace([[0, 10], [0, 20]], random=Model(rng=42).random)

    assert space.in_bounds(np.array([1.0, 2.0]))
    assert space.in_bounds(np.array([0.0, 20.0]))
    assert space.in_bounds(np.array([10, 0]))
    assert not space.in_bounds(np.array([10.0000001, 5]))
    assert not space.in_bounds(np.array([np.nan, 5]))
    assert not space.in_bounds(np.array([np.inf, 5]))

    message = "point has 1 coordinate, but the space has 2 dimensions"
    with pytest.raises(ValueError, match=message):
        space.in_bounds(np.array([5.0]))
    message = "point has 3 coordinates, but the space has 2 dimensions"
    with pytest.raises(ValueError, match=message):
        space.in_bounds(np.array([5.0, 5.0, 5.0]))

    message = "point has 0 coordinates, but the space has 2 dimensions"
    with pytest.raises(ValueError, match=message):
        space.in_bounds(np.array(5.0))

    line = ContinuousSpace([[0, 10]], random=Model(rng=42).random)
    assert line.in_bounds(np.array([10.0]))
    message = "point has 2 coordinates, but the space has 1 dimension$"
    with pytest.raises(ValueError, match=message):
        line.in_bounds(np.array([1.0, 2.0]))


def test_float32_bounds_match_agent_placement():
    """Single and batched float32 points follow the same bounds as placement."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 0.1], [0, 1]], torus=False, random=model.random)

    # The nearest float32 to 0.1 lies just above the upper bound.
    outside = np.array([0.1, 0.5], dtype=np.float32)
    assert not space.in_bounds(outside)
    assert not space.in_bounds(outside[None, :])
    with pytest.raises(ValueError, match="outside the bounds of the space"):
        ContinuousSpaceAgent(model, space, position=outside)

    inside = np.array([0.05, 0.5], dtype=np.float32)
    assert space.in_bounds(inside)
    assert space.in_bounds(inside[None, :])
    agent = ContinuousSpaceAgent(model, space, position=inside)
    np.testing.assert_array_equal(agent.position, inside)


def test_torus_wraps_float32_point_above_upper_bound():
    """A float32 point just outside the torus wraps like its float64 equivalent."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 0.1], [0, 1]], torus=True, random=model.random)
    point = np.array([0.1, 0.5], dtype=np.float32)

    expected = space.torus_correct(point.astype(float))
    np.testing.assert_array_equal(space._wrap_point(point), expected)


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ([11, 0.2], [1, 0.2]),
        (np.array([[-1, 0.2], [3, 10], [4, 0.3]]), [[9, 0.2], [3, -10], [4, 0.3]]),
    ],
)
def test_torus_preserves_interior_coordinates(point, expected):
    """Wrapping one axis must preserve interior coordinates exactly."""
    space = ContinuousSpace(
        [[0, 10], [-10, 10]], torus=True, random=Model(rng=42).random
    )
    np.testing.assert_array_equal(space.torus_correct(point), expected)


def test_torus_roundoff_keeps_position_in_bounds():
    """Moving just below the lower bound must not wrap past the upper bound."""
    model = Model(rng=42)
    space = ContinuousSpace([[-0.1, 0.2], [0, 1]], torus=True, random=model.random)
    agent = ContinuousSpaceAgent(model, space, position=[0.18, 0.5])

    point = agent.position + np.array([-0.28, 0.0])
    agent.position = point
    assert space.in_bounds(agent.position)
    assert space.in_bounds(agent.position[None, :])
    np.testing.assert_array_equal(space.torus_correct(point), [0.2, 0.5])

    batch = np.array([point, [0.0, 1.75]])
    np.testing.assert_array_equal(space.torus_correct(batch), [[0.2, 0.5], [0.0, 0.75]])
    assert np.isnan(space.torus_correct([np.nan, 0.5])[0])


def test_in_bounds_several_points():
    """in_bounds checks that every point of an array of points is inside."""
    space = ContinuousSpace([[0, 10], [0, 20]], random=Model(rng=42).random)

    assert space.in_bounds(np.array([[1, 2], [10, 20]]))
    assert not space.in_bounds(np.array([[1, 2], [30, 4]]))
    assert space.in_bounds(np.array([[1, 2], [3, 4]]))
    assert not space.in_bounds(np.array([[1, 2], [-1, 4]]))
    assert space.in_bounds(np.empty((0, 2)))

    message = "points have 3 coordinates, but the space has 2 dimensions"
    with pytest.raises(ValueError, match=message):
        space.in_bounds(np.ones((4, 3)))


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([5.0], "point has 1 coordinate, but the space has 2 dimensions"),
        ([1.0, 2.0, 3.0], "point has 3 coordinates, but the space has 2 dimensions"),
        (5.0, "point has 0 coordinates, but the space has 2 dimensions"),
        ([[1.0, 2.0]], r"expected one point with 2 coordinates, got .* \(1, 2\)"),
        ([np.nan, 5.0], "NaN or infinite"),
        ([11.0, 5.0], "outside the bounds of the space"),
    ],
)
def test_check_point_rejects_invalid_points(value, message):
    """A point needs one coordinate per dimension, finite and inside the space."""
    space = ContinuousSpace([[0, 10], [0, 10]], random=Model(rng=42).random)
    with pytest.raises(ValueError, match=message):
        space._check_point(value)


def test_check_point_returns_floats_wrapped_on_a_torus():
    """A valid point comes back as floats, and a torus wraps it into the space."""
    space = ContinuousSpace([[0, 10], [0, 10]], random=Model(rng=42).random)
    point = space._check_point((1, 10))
    assert point.dtype == float
    np.testing.assert_array_equal(point, [1.0, 10.0])

    torus = ContinuousSpace([[0, 10], [0, 10]], torus=True, random=Model().random)
    np.testing.assert_array_equal(torus._check_point([12.0, -1.0]), [2.0, 9.0])


@pytest.mark.parametrize("torus", [False, True])
@pytest.mark.parametrize("point", [[np.nan, 5.0], [5.0, np.inf], [-np.inf, 5.0]])
def test_agent_position_rejects_nan_and_inf(torus, point):
    """NaN or infinite coordinates raise in bounded and torus spaces; nothing moves."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)
    agent = ContinuousSpaceAgent(model, space, position=[3.0, 3.0])

    with pytest.raises(ValueError, match="NaN or infinite"):
        agent.position = point
    np.testing.assert_array_equal(agent.position, [3.0, 3.0])


def test_agent_position_is_a_copy():
    """A rejected move leaves the agent in place, and a saved position doesn't change."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    agent = ContinuousSpaceAgent(model, space, position=[9.5, 5.0])

    with pytest.raises(ValueError):
        agent.position += np.array([1.0, 0.0])
    assert agent.position.tolist() == [9.5, 5.0]

    before = agent.position
    agent.position = [6.0, 5.0]
    assert before.tolist() == [9.5, 5.0]


def test_continuous_space_torus_out_of_bounds_query():
    """Test torus distances and difference vectors for out-of-bounds query points.

    On a torus, a query point is equivalent to its wrapped counterpart, so points
    differing by whole multiples of the space size must yield identical results.
    Agent positions are wrapped on assignment, but query points are not, so only
    the query side can violate this.
    """
    model = Model(rng=42)
    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=True, random=model.random)

    ContinuousSpaceAgent(model, space, position=[0.1, 0.1])

    # every point here is congruent to [0.9, 0.1] modulo the space size
    congruent_points = [
        [0.9, 0.1],
        [1.9, 0.1],
        [2.9, 0.1],
        [-0.1, 0.1],
        [-1.1, 0.1],
    ]

    # the largest separation possible on a torus is half of its diagonal
    max_distance = np.linalg.norm(space.size / 2)

    for point in congruent_points:
        _, distances = space.calculate_distances(point)
        assert np.allclose(distances, [0.2]), point
        assert np.all(distances <= max_distance), point

    for point in congruent_points:
        vector = space.calculate_difference_vector(point)
        assert np.allclose(vector, [0.2, 0.0]), point
        assert np.all(np.abs(vector) <= space.size / 2), point


def test_continuous_space_torus_unsigned_query():
    """Unsigned coordinates below the lower bound wrap without underflow."""
    model = Model(rng=42)
    dimensions = np.array([[100, 200], [100, 200]], dtype=np.uint16)
    space = ContinuousSpace(dimensions, torus=True, random=model.random)
    wrapped = np.array([190, 150], dtype=np.uint16)
    agent = ContinuousSpaceAgent(model, space, position=wrapped)

    for point in (np.array([90, 150], dtype=np.uint16), wrapped):
        np.testing.assert_array_equal(space.torus_correct(point), wrapped)
        _, distances = space.calculate_distances(point)
        np.testing.assert_array_equal(distances, [0])
        np.testing.assert_array_equal(
            space.calculate_difference_vector(point), [[0, 0]]
        )
        agents, _ = space.get_agents_in_radius(point, radius=1)
        assert agents == [agent]


def test_continuous_space_torus_agent_queries_skip_bounds_check():
    """Agents query with their own position, which is always inside the space.

    The bounds check is skipped for those queries, but not for other queries.
    """
    model = Model(rng=42)
    space = ContinuousSpace([[0, 1], [0, 1]], torus=True, random=model.random)
    agent = ContinuousSpaceAgent(model, space, position=[0.1, 0.1])
    other = ContinuousSpaceAgent(model, space, position=[0.9, 0.1])

    with (
        patch.object(space, "_wrap_point", wraps=space._wrap_point) as wrap_point,
        patch.object(
            space, "_validate_point", wraps=space._validate_point
        ) as validate_point,
    ):
        agents, distances = agent.get_neighbors_in_radius(radius=0.5)
        assert agents == [other]
        assert np.allclose(distances, [0.2])
        agents, distances = agent.get_nearest_neighbors(k=1)
        assert agents == [other]
        assert np.allclose(distances, [0.2])
        wrap_point.assert_not_called()
        validate_point.assert_not_called()

        space.get_agents_in_radius([0.1, 0.1], radius=0.5)
        space.get_k_nearest_agents([0.1, 0.1], k=1)
        assert wrap_point.call_count == 2
        assert validate_point.call_count == 2


@pytest.mark.parametrize(
    "agents_factory",
    [
        list,
        tuple,
        lambda agents: (agent for agent in agents),
        iter,
    ],
    ids=["list", "tuple", "generator", "iterator"],
)
@pytest.mark.parametrize("torus", [False, True], ids=["euclidean", "torus"])
def test_calculate_distances_with_agent_iterables(agents_factory, torus):
    """Distances and returned agents stay aligned for all supported iterables."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)
    agents = [
        ContinuousSpaceAgent(model, space, position=[x, 0.0]) for x in (1.0, 2.0, 4.0)
    ]
    point = [0.0, 0.0]
    selected_agents = [agents[1], agents[0]]

    returned_agents, distances = space.calculate_distances(
        point, agents=agents_factory(selected_agents)
    )

    assert isinstance(returned_agents, list)
    assert returned_agents == selected_agents
    np.testing.assert_allclose(distances, [2.0, 1.0])
    np.testing.assert_allclose(
        distances,
        [np.linalg.norm(agent.position - point) for agent in selected_agents],
    )


def test_calculate_distances_with_empty_agent_generator():
    """An empty one-shot iterable returns empty distances and agents."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)

    agents, distances = space.calculate_distances([0.0, 0.0], agents=(a for a in []))

    assert distances.shape == (0,)
    assert agents == []


def test_calculate_distances_iterates_supplied_agents_once():
    """The input iterable is materialized with a single iteration."""

    class CountingIterable:
        def __init__(self, agents):
            self.agents = agents
            self.iterations = 0

        def __iter__(self):
            self.iterations += 1
            return iter(self.agents)

    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    agent = ContinuousSpaceAgent(model, space, position=[1.0, 0.0])
    supplied_agents = CountingIterable([agent])

    returned_agents, distances = space.calculate_distances(
        [0.0, 0.0], agents=supplied_agents
    )

    assert supplied_agents.iterations == 1
    assert returned_agents == [agent]
    np.testing.assert_allclose(distances, [1.0])


def test_continous_space_difference_vector():
    """Test ContinuousSpace.get_difference_vector method."""
    # non torus
    model = Model(rng=42)
    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=False, random=model.random)

    ContinuousSpaceAgent(model, space, position=[0.1, 0.1])

    vector = space.calculate_difference_vector([0.1, 0.9])
    assert np.all(vector == [0, -0.8])

    vector = space.calculate_difference_vector([0.9, 0.1])
    assert np.all(vector == [-0.8, 0])

    # torus
    model = Model(rng=42)
    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=True, random=model.random)

    ContinuousSpaceAgent(model, space, position=[0.1, 0.1])

    vector = space.calculate_difference_vector([0.1, 0.9])
    assert np.allclose(vector, [0, 0.2])

    vector = space.calculate_difference_vector([0.9, 0.1])
    assert np.allclose(vector, [0.2, 0])

    vector = space.calculate_difference_vector([0.9, 0.9])
    assert np.allclose(vector, [0.2, 0.2])


@pytest.mark.parametrize(
    ("torus", "point", "k", "expected"),
    [
        (False, [0.1, 0.1], 1, [0]),
        (False, [0.5, 0.1], 2, [0.4, 0.4]),
        (True, [0.0, 0.1], 2, [0.1, 0.1]),
    ],
)
def test_get_k_nearest_agents(torus, point, k, expected):
    """The k nearest agents are found, on a torus also over the edge."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 1], [0, 1]], torus=torus, random=model.random)
    for position in ([0.1, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.9], [0.5, 0.5]):
        ContinuousSpaceAgent(model, space, position=position)
    agents, distances = space.get_k_nearest_agents(point, k=k)
    assert len(agents) == k
    np.testing.assert_allclose(distances, expected)


def test_continuous_space_get_agents_in_radius():  # noqa: D103
    # non torus
    model = Model(rng=42)
    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=False, random=model.random)

    positions = [
        [0.1, 0.1],
        [0.1, 0.9],
        [0.9, 0.1],
        [0.9, 0.9],
        [0.5, 0.5],
    ]

    for position in positions:
        ContinuousSpaceAgent(model, space, position=position)

    agents, distances = space.get_agents_in_radius([0.1, 0.1], radius=0.1)
    assert len(agents) == 1
    assert np.allclose(
        distances,
        [
            0,
        ],
    )

    agents, distances = space.get_agents_in_radius([0.5, 0.1], radius=0.4)
    assert len(agents) == 3
    assert np.allclose(distances, [0.4, 0.4, 0.4])

    agents, distances = space.get_agents_in_radius([0.5, 0.5], radius=1)
    assert len(agents) == 5

    # torus
    model = Model(rng=42)
    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=True, random=model.random)

    positions = [
        [0.1, 0.1],
        [0.1, 0.9],
        [0.9, 0.1],
        [0.9, 0.9],
        [0.5, 0.5],
    ]

    for position in positions:
        ContinuousSpaceAgent(model, space, position=position)

    agents, distances = space.get_agents_in_radius([0.0, 0.1], radius=0.1)
    assert len(agents) == 2
    assert np.allclose(distances, [0.1, 0.1])


@pytest.mark.parametrize(
    ("torus", "nearest"), [(False, [0.8, 0.8]), (True, [0.2, 0.2])]
)
def test_neighbor_methods(torus, nearest):
    """An agent finds the others by radius or number, not itself."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 1], [0, 1]], torus=torus, random=model.random)
    for position in ([0.1, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.9], [0.4, 0.95]):
        corner = ContinuousSpaceAgent(model, space, position=position)
    center = ContinuousSpaceAgent(model, space, position=[0.5, 0.5])
    corner.remove()

    assert len(center.get_neighbors_in_radius(1)[0]) == 4
    assert len(center.get_neighbors_in_radius(0.1)[0]) == 0
    center.remove()
    agents, distances = space.active_agents[0].get_nearest_neighbors(k=2)
    assert len(agents) == 2
    np.testing.assert_allclose(distances, nearest)


@pytest.mark.parametrize("removed", [[1], [4], [2, 0]])
def test_agent_removal_no_ghost_entries(removed):
    """Removing an agent leaves no stale index behind (#3029)."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=False, random=model.random)
    agents = [ContinuousSpaceAgent(model, space, position=[i, i]) for i in range(5)]
    for i in removed:
        space._remove_agent(agents[i])

    assert set(space.active_agents) == {
        agent for i, agent in enumerate(agents) if i not in removed
    }
    assert space._index_to_agent == dict(enumerate(space.active_agents))
    assert all(agent._mesa_index == i for i, agent in space._index_to_agent.items())


def test_continuous_space_k_larger_than_population():
    """Test that k larger than population returns all agents with a warning."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)

    ContinuousSpaceAgent(model, space, position=np.array([1.0, 1.0]))

    ContinuousSpaceAgent(model, space, position=np.array([9.0, 9.0]))

    with pytest.warns(UserWarning, match="only 2 agent"):
        agents, dists = space.get_k_nearest_agents(np.array([5.0, 5.0]), k=10)

    assert len(agents) == 2
    assert len(dists) == 2


def test_continuous_space_k_empty_space():
    """Test that empty space returns no agents."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)

    agents, dists = space.get_k_nearest_agents(np.array([5.0, 5.0]), k=1)

    assert agents == []
    assert len(dists) == 0


def test_continuous_space_k_zero():
    """Test that k=0 returns empty result."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)

    ContinuousSpaceAgent(model, space, position=np.array([1.0, 1.0]))

    agents, dists = space.get_k_nearest_agents(np.array([5.0, 5.0]), k=0)

    assert agents == []
    assert len(dists) == 0


def test_get_nearest_neighbors_co_located_agents():
    """Test that co-located agents get exactly k neighbors, never themselves."""
    model = Model(rng=1)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    agents = [ContinuousSpaceAgent(model, space, position=(5.0, 5.0)) for _ in range(5)]

    for agent in agents:
        for k in (1, 2, 4):
            neighbors, distances = agent.get_nearest_neighbors(k=k)
            assert len(neighbors) == k
            assert len(distances) == k
            assert agent not in neighbors
            # repeated queries return the same neighbors
            assert agent.get_nearest_neighbors(k=k)[0] == neighbors


def test_get_nearest_neighbors_zero_k_and_warning():
    """k=0 returns empty even with co-located agents, and warnings reflect k excluding self."""
    model = Model(rng=1)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    a1 = ContinuousSpaceAgent(model, space, position=(5.0, 5.0))
    a2 = ContinuousSpaceAgent(model, space, position=(5.0, 5.0))

    neighbors, dists = a2.get_nearest_neighbors(k=0)
    assert neighbors == []
    assert len(dists) == 0

    with pytest.warns(UserWarning, match=r"Requested k=2.*only 1 agent\(s\)"):
        neighbors, dists = a1.get_nearest_neighbors(k=2)
    assert neighbors == [a2]
    assert len(dists) == 1


def test_pickled_space_keeps_position_view():
    """After unpickling, positions written through agents must reach the space array."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    ContinuousSpaceAgent(model, space, position=[1.0, 1.0])

    restored = pickle.loads(pickle.dumps(model))  # noqa: S301
    restored_agent = next(iter(restored.agents))
    restored_agent.position = [5.0, 5.0]

    space = restored_agent.space
    assert space._agent_positions[restored_agent._mesa_index].tolist() == [5.0, 5.0]
    assert np.shares_memory(space.agent_positions, space._agent_positions)


def test_continuous_space_agent_repeated_remove():
    """Test that removing a ContinuousSpaceAgent repeatedly is a safe no-op."""
    model = Model(rng=42)
    dimensions = np.asarray([[0, 10], [0, 10]])
    space = ContinuousSpace(dimensions, torus=False, random=model.random)

    agent = ContinuousSpaceAgent(model, space, position=[5.0, 5.0])

    assert agent in space.active_agents
    assert agent in model.agents
    assert agent._mesa_index is not None
    assert agent.space is space

    # First removal removes agent from model and space
    agent.remove()
    assert agent.space is None
    assert agent._mesa_index is None
    assert agent not in model.agents
    assert agent not in space.active_agents

    # Repeated removal should safely no-op, preserving idempotency
    agent.remove()
    assert agent._removed
    assert agent.space is None
    assert agent._mesa_index is None


def test_agent_needs_a_position():
    """The position is a required keyword, so no agent exists without one."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)

    with pytest.raises(TypeError):
        ContinuousSpaceAgent(model, space)
    with pytest.raises(TypeError):
        ContinuousSpaceAgent(model, space, [1.0, 1.0])
    assert len(space.active_agents) == 0
    assert len(model.agents) == 0


@pytest.mark.parametrize(
    "point", [[1.0], [1.0, 2.0, 3.0], [np.nan, 5.0], [5.0, np.inf], [11.0, 5.0]]
)
def test_invalid_position_leaves_no_agent_behind(point):
    """An invalid position raises before the agent is added to the model or space."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    ContinuousSpaceAgent(model, space, position=[1.0, 1.0])

    with pytest.raises(ValueError):
        ContinuousSpaceAgent(model, space, position=point)

    assert len(model.agents) == 1
    assert len(space.active_agents) == 1
    assert space.agent_positions.shape == (1, 2)
    np.testing.assert_array_equal(space.agent_positions, [[1.0, 1.0]])


def test_torus_position_is_wrapped_when_the_agent_is_created():
    """On a torus a position outside the bounds wraps, as the setter does."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 1], [0, 1]], torus=True, random=model.random)

    agent = ContinuousSpaceAgent(model, space, position=[1.1, -0.1])

    np.testing.assert_allclose(agent.position, [0.1, 0.9])


def test_new_agent_does_not_inherit_a_removed_position():
    """A new agent starts at its own position, not at that of an agent removed before."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    first = ContinuousSpaceAgent(model, space, position=[1.0, 1.0])
    last = ContinuousSpaceAgent(model, space, position=[2.0, 2.0])
    last.remove()
    first.remove()

    agent = ContinuousSpaceAgent(model, space, position=[7.0, 8.0])

    np.testing.assert_array_equal(agent.position, [7.0, 8.0])
    assert space.agent_positions.shape == (1, 2)
    assert not np.isnan(space.agent_positions).any()


@pytest.mark.parametrize("torus", [False, True])
@pytest.mark.parametrize("radius", [3, 4])
def test_distance_query_allows_removal_during_iteration(torus, radius):
    """All qualifying agents must be removed without skipping any."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)

    original = [
        ContinuousSpaceAgent(model, space, position=[x, 0]) for x in (1, 2, 3, 4)
    ]

    agents, distances = space.calculate_distances([0, 0])

    for agent, distance in zip(agents, distances):
        if distance <= radius:
            agent.remove()

    expected = original[radius:]
    assert list(space.agents) == expected
    assert list(model.agents) == expected


@pytest.mark.parametrize("torus", [False, True])
def test_distance_query_preserves_alignment_after_removal(torus):
    """Previously returned distances must stay aligned with their agents."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)

    original = [ContinuousSpaceAgent(model, space, position=[x, 0]) for x in (1, 2, 3)]

    agents, distances = space.calculate_distances([0, 0])
    original[0].remove()

    assert agents == original
    np.testing.assert_allclose(distances, [1, 2, 3])


@pytest.mark.parametrize("torus", [False, True])
def test_distance_query_returns_independent_agent_list(torus):
    """Changing the returned list must not alter space membership."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)

    agent = ContinuousSpaceAgent(model, space, position=[1, 0])
    agents, _ = space.calculate_distances([0, 0])

    agents.clear()

    assert list(space.agents) == [agent]
    assert len(space.agent_positions) == 1
    assert agent in model.agents


@pytest.mark.parametrize(
    "method",
    ["calculate_distances", "calculate_difference_vector"],
)
@pytest.mark.parametrize("torus", [False, True])
@pytest.mark.parametrize("mixed_agents", [False, True])
def test_spatial_query_rejects_foreign_agent(method, torus, mixed_agents):
    """Spatial queries must reject agents belonging to another space."""
    model = Model(rng=42)

    space_a = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)
    space_b = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)

    agent_a = ContinuousSpaceAgent(model, space_a, position=[1.0, 0.0])
    agent_b = ContinuousSpaceAgent(model, space_b, position=[8.0, 0.0])

    agents = [agent_a, agent_b] if mixed_agents else [agent_b]

    with pytest.raises(ValueError):
        getattr(space_a, method)([0.0, 0.0], agents=agents)


@pytest.mark.parametrize(
    "method",
    ["calculate_distances", "calculate_difference_vector"],
)
def test_spatial_query_rejects_removed_agent(method):
    """Removed agents must not participate in spatial queries."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)

    agent = ContinuousSpaceAgent(model, space, position=[1.0, 0.0])
    agent.remove()

    with pytest.raises(ValueError):
        getattr(space, method)([0.0, 0.0], agents=[agent])


@pytest.mark.parametrize(
    "method",
    ["calculate_distances", "calculate_difference_vector"],
)
def test_spatial_query_rejects_unplaced_agent(method):
    """Agents without a spatial location must be rejected."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    agent = Agent(model)

    with pytest.raises(ValueError, match="Agent is not in this space"):
        getattr(space, method)([0.0, 0.0], agents=[agent])


@pytest.mark.parametrize("radius", [-0.1, 0])
def test_get_neighbors_in_radius_empty_and_negative_radius(radius):
    """Negative or zero radius on a solo agent returns empty results without IndexError."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    agent = ContinuousSpaceAgent(model, space, position=[5.0, 5.0])

    neighbors, dists = agent.get_neighbors_in_radius(radius=radius)
    assert neighbors == []
    assert len(dists) == 0


def test_get_neighbors_in_radius_excludes_self():
    """get_neighbors_in_radius excludes self for zero and positive radii."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    agent = ContinuousSpaceAgent(model, space, position=[5.0, 5.0])
    colocated = ContinuousSpaceAgent(model, space, position=[5.0, 5.0])
    nearby = ContinuousSpaceAgent(model, space, position=[6.0, 5.0])
    far = ContinuousSpaceAgent(model, space, position=[9.0, 9.0])

    neighbors_zero, dists_zero = agent.get_neighbors_in_radius(radius=0)
    assert neighbors_zero == [colocated]
    np.testing.assert_allclose(dists_zero, [0.0])

    neighbors_pos, dists_pos = agent.get_neighbors_in_radius(radius=1.5)
    assert set(neighbors_pos) == {colocated, nearby}
    assert agent not in neighbors_pos
    assert far not in neighbors_pos
    np.testing.assert_allclose(dists_pos, [0.0, 1.0])


@pytest.mark.parametrize("torus", [False, True])
@pytest.mark.parametrize("ndims", [1, 2, 3])
@pytest.mark.parametrize("parts, radius", [(1, 0), (1, 1), (1, 100), (10, 0.5)])
def test_get_pairs_in_radius(torus, ndims, parts, radius):
    """Each pair is returned once, and matches a query for every agent."""
    model = Model(rng=42)
    space = ContinuousSpace([[-1, 2]] * ndims, torus=torus, random=model.random)
    # Whole numbers, so some agents share a place, are on an edge, or are exactly
    # the radius apart. Tenths aren't exact, so those also test the rounding.
    size = (40, ndims)
    for position in model.rng.integers(-parts, 2 * parts, size, endpoint=True):
        ContinuousSpaceAgent(model, space, position=position / parts)
    space.active_agents[3].remove()

    expected = {
        frozenset((agent, other)): distance
        for agent in space.agents
        for other, distance in zip(*agent.get_neighbors_in_radius(radius))
    }
    firsts, seconds, distances = space.get_pairs_in_radius(radius)
    pairs = [frozenset(pair) for pair in zip(firsts, seconds)]

    assert len(pairs) == len(expected) > 0
    assert dict(zip(pairs, distances)) == pytest.approx(expected)


def test_get_pairs_in_radius_order():
    """The pairs are in the order of the agents in the space."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10]], random=model.random)
    a, b, c = (ContinuousSpaceAgent(model, space, position=[x]) for x in (3, 1, 2))

    firsts, seconds, distances = space.get_pairs_in_radius(5)
    assert list(zip(firsts, seconds)) == [(a, b), (a, c), (b, c)]
    np.testing.assert_allclose(distances, [2, 1, 1])


@pytest.mark.parametrize("torus", [False, True])
@pytest.mark.parametrize("n_agents, radius", [(0, 2), (1, 2), (2, -1)])
def test_get_pairs_in_radius_without_pairs(torus, n_agents, radius):
    """Without pairs, the lists and the distances are empty."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)
    for _ in range(n_agents):
        ContinuousSpaceAgent(model, space, position=[5, 5])

    firsts, seconds, distances = space.get_pairs_in_radius(radius)
    assert firsts == seconds == []
    assert distances.shape == (0,)


def test_toroidal_difference_vector_half_period():
    """Preserve displacement direction at half-period ties."""
    model = Model(rng=42)
    space = ContinuousSpace(
        [[0, 10], [0, 20], [0, 30]],
        torus=True,
        random=model.random,
    )

    a = ContinuousSpaceAgent(model, space, position=[5, 0, 15])
    b = ContinuousSpaceAgent(model, space, position=[0, 19, 16])

    result = space.calculate_difference_vector([0, 10, 0], agents=[b, a])

    np.testing.assert_array_equal(result, [[0, 9, -14], [-5, 10, -15]])
    assert result.dtype == np.dtype(float)


def test_toroidal_difference_vector_empty_space():
    """Preserve the shape and dtype of empty results."""
    model = Model(rng=42)
    space = ContinuousSpace(
        [[0, 10], [0, 10]],
        torus=True,
        random=model.random,
    )

    result = space.calculate_difference_vector([0, 0])

    assert result.shape == (0, 2)
    assert result.dtype == np.dtype(float)


@pytest.mark.parametrize("torus", [False, True])
def test_single_nearest_neighbor_after_removal(torus):
    """Single-neighbor queries preserve creation-order ties after removal."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)

    query = ContinuousSpaceAgent(model, space, position=(5, 5))
    removed = ContinuousSpaceAgent(model, space, position=(9, 9))
    earlier = ContinuousSpaceAgent(model, space, position=(4, 5))
    later = ContinuousSpaceAgent(model, space, position=(6, 5))

    removed.remove()

    neighbors, distances = query.get_nearest_neighbors(k=1)
    assert neighbors == [earlier]
    np.testing.assert_allclose(distances, [1.0])

    # The closest agent should win when the tie disappears.
    later.position = (5, 5)
    neighbors, distances = query.get_nearest_neighbors(k=1)
    assert neighbors == [later]
    np.testing.assert_allclose(distances, [0.0])


@pytest.mark.parametrize("torus", [False, True])
def test_single_nearest_neighbor_nan_distance_fallback(torus):
    """Single-neighbor queries retain the fallback for NaN distances."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)

    agent = ContinuousSpaceAgent(model, space, position=(5, 5))

    neighbors, distances = space.get_k_nearest_agents((np.nan, 5), k=1)

    assert neighbors == [agent]
    assert distances.shape == (1,)
    assert np.isnan(distances[0])


@pytest.mark.parametrize("by_keyword", [False, True])
def test_continuous_space_agent_create_agents(by_keyword):
    """create_agents works on ContinuousSpaceAgent, with a position per agent."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    positions = model.rng.random((3, 2)) * 10

    if by_keyword:
        agents = ContinuousSpaceAgent.create_agents(
            model, 3, space=space, position=positions
        )
    else:
        agents = ContinuousSpaceAgent.create_agents(model, 3, space, position=positions)

    assert len(agents) == 3
    for agent, position in zip(agents, positions):
        assert agent.model is model
        assert agent.space is space
        np.testing.assert_array_equal(agent.position, position)


def test_continuous_space_agent_swapped_model_and_space():
    """The order before Mesa 4.0, (space, model), raises and leaves no agent behind."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)

    with pytest.raises(TypeError, match="space must be a ContinuousSpace, got Model"):
        ContinuousSpaceAgent(space, model, position=(1.0, 2.0))

    assert len(model.agents) == 0
    assert len(space.agents) == 0


@pytest.mark.parametrize(("k", "expected"), [(3, [3, 1, 5]), (5, [3, 1, 5, 0, 2])])
def test_tied_agents_are_returned_in_insertion_order(k, expected):
    """At equal distances the oldest agents come first, also at the cutoff."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 1000], [0, 1000]], random=model.random)
    agents = [
        ContinuousSpaceAgent(model, space, position=position)
        for position in (
            (480, 500),  # distance 20
            (510, 500),  # distance 10
            (480, 500),  # distance 20
            (502, 500),  # distance 2
            (500, 520),  # distance 20
            (500, 510),  # distance 10
            (480, 500),  # distance 20
            (520, 500),  # distance 20
        )
    ]
    nearest, distances = space.get_k_nearest_agents((500, 500), k=k)
    assert nearest == [agents[i] for i in expected]
    np.testing.assert_allclose(distances, [2, 10, 10, 20, 20][:k])


def test_k_nearest_agents_are_sorted_by_distance():
    """Agents are returned nearest first, not in argpartition order (#5118)."""
    model = Model(rng=0)
    space = ContinuousSpace([[0, 100], [0, 100]], random=model.random)
    for position in np.random.default_rng(0).uniform(0, 100, size=(1000, 2)):
        ContinuousSpaceAgent(model, space, position=position)

    _, distances = space.get_k_nearest_agents((50, 50), k=200)
    expected = np.sort(space.calculate_distances((50, 50))[1])[:200]
    np.testing.assert_allclose(distances, expected)

    _, distances = space.active_agents[0].get_nearest_neighbors(k=200)
    assert len(distances) == 200
    assert np.all(np.diff(distances) >= 0)


def test_ties_keep_insertion_order_after_removal():
    """Removing an agent does not change the order of the remaining ties."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    first, second, third = (
        ContinuousSpaceAgent(model, space, position=position)
        for position in ([4, 5], [5, 6], [6, 5])
    )
    first.remove()
    assert space.active_agents == [third, second]
    assert space.get_k_nearest_agents((5, 5), k=1)[0] == [second]
    assert space.get_k_nearest_agents((5, 5), k=2)[0] == [second, third]


@pytest.mark.parametrize(
    ("torus", "start", "target", "distance", "expected"),
    [
        (False, (10, 50), (90, 50), 5, (15, 50)),
        (True, (10, 50), (90, 50), 15, (95, 50)),  # across the edge is shorter
        (True, (0, 50), (50, 50), 1, (99, 50)),  # as calculate_difference_vector
        (False, (10, 50), (13, 54), 100, (13, 54)),  # not past the target
        (False, (10, 50), (10, 50), 0, (10, 50)),  # already there
    ],
)
def test_calculate_point_towards(torus, start, target, distance, expected):
    """A step to a target takes the shortest way, and stops at the target."""
    random = Model(rng=42).random
    space = ContinuousSpace([[0, 100], [0, 100]], torus=torus, random=random)
    target = np.array(target, dtype=float)
    point = space.calculate_point_towards(start, target, distance)
    np.testing.assert_allclose(point, expected)
    assert not np.shares_memory(point, target)


def test_calculate_point_towards_arrives_despite_rounding():
    """Ten steps of 0.1 cover a distance of 1 exactly."""
    space = ContinuousSpace([[0, 1], [0, 1]], random=Model(rng=42).random)
    point = (0, 0)
    for _ in range(10):
        point = space.calculate_point_towards(point, (1, 0), 0.1)
    assert tuple(point) == (1, 0)


@pytest.mark.parametrize("distance", [-1, np.nan])
def test_calculate_point_towards_invalid_distance(distance):
    """A negative or NaN distance raises, also at the target."""
    space = ContinuousSpace([[0, 100], [0, 100]], random=Model(rng=42).random)
    with pytest.raises(ValueError, match="distance"):
        space.calculate_point_towards((1, 1), (1, 1), distance)


def test_calculate_difference_vector_to_points():
    """Points can be used instead of agents, one or several at a time."""
    random = Model(rng=42).random
    space = ContinuousSpace([[0, 100], [0, 100]], torus=True, random=random)
    vector = space.calculate_difference_vector((10, 50), points=(90, 60))
    np.testing.assert_allclose(vector, (-20, 10))
    # the second point is outside the bounds, and wraps to (90, 60)
    vectors = space.calculate_difference_vector((10, 50), points=[(20, 50), (190, 60)])
    np.testing.assert_allclose(vectors, [(10, 0), (-20, 10)])
    # a point on the upper bound stays there, like an agent
    vector = space.calculate_difference_vector((50, 50), points=(100, 50))
    np.testing.assert_allclose(vector, (-50, 0))
    assert space.calculate_difference_vector((10, 50), points=[]).shape == (0, 2)

    space = ContinuousSpace([[0, 100], [0, 100]], random=random)
    vector = space.calculate_difference_vector((10, 50), points=(190, 60))
    np.testing.assert_allclose(vector, (180, 10))  # nothing wraps without a torus

    with pytest.raises(ValueError, match="coordinates"):
        space.calculate_difference_vector((10, 50), points=(1, 2, 3))
    with pytest.raises(ValueError, match="not both"):
        space.calculate_difference_vector((10, 50), agents=[], points=(1, 2))


@pytest.mark.parametrize(
    ("torus", "point", "expected"),
    [
        (False, (5, 5), (5, 5)),
        (False, (12, 5), (10, 5)),
        (False, (-1, 12), (0, 10)),
        (True, (12, 5), (2, 5)),
    ],
)
def test_clip(torus, point, expected):
    """A point outside ends at the closest point inside, or wraps on a torus."""
    space = ContinuousSpace(
        [[0, 10], [0, 10]], torus=torus, random=Model(rng=42).random
    )
    np.testing.assert_allclose(space.clip(point), expected)
    with pytest.raises(ValueError, match="coordinate"):
        space.clip((5,))


@pytest.mark.parametrize("torus", [False, True])
def test_get_agents_in_radius_boundary_and_extreme_radii(torus):
    """Squared-distance filtering matches exact sqrt(sq) <= radius on edge cases."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)
    # 0.3**2 + 0.4**2 is 1 ULP above 0.5**2 in float64, yet sqrt(...) == 0.5.
    exact = ContinuousSpaceAgent(model, space, position=[0.3, 0.4])
    # Inside the squared-distance slack halo, but strictly outside radius=0.5.
    just_outside = ContinuousSpaceAgent(
        model, space, position=[0.5 * (1.0 + 1e-13), 0.0]
    )
    colocated = ContinuousSpaceAgent(model, space, position=[0.0, 0.0])

    agents, dists = space.get_agents_in_radius([0.0, 0.0], radius=0.5)
    assert agents == [exact, colocated]
    assert just_outside not in agents
    np.testing.assert_allclose(dists, [0.5, 0.0])

    # Tiny radius whose square underflows to 0.0, and huge/inf/NaN radii
    agents, _ = space.get_agents_in_radius([0.0, 0.0], radius=1e-200)
    assert agents == [colocated]

    for radius in (1e200, np.inf):
        agents, _ = space.get_agents_in_radius([0.0, 0.0], radius=radius)
        assert agents == [exact, just_outside, colocated]

    agents, dists = space.get_agents_in_radius([0.0, 0.0], radius=np.nan)
    assert agents == []
    assert dists.shape == (0,)


def test_toroidal_difference_vector_unequal_axes_and_legacy_state():
    """Fast-path and wrapping agree on unequal torus axes and restored state."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 100]], torus=True, random=model.random)
    ContinuousSpaceAgent(model, space, position=[2.0, 12.0])
    ContinuousSpaceAgent(model, space, position=[9.0, 20.0])

    # Strictly within half the shortest axis (5.0): takes the no-wrap fast path
    near = space.calculate_difference_vector(
        [1.0, 10.0], agents=[space.active_agents[0]]
    )
    np.testing.assert_allclose(near, [[1.0, 2.0]])
    assert near.dtype == np.dtype(float)

    # First axis wraps (9 - 1 = 8 -> -2), second axis does not (20 - 10 = 10 < 50)
    mixed = space.calculate_difference_vector(
        [1.0, 10.0], agents=[space.active_agents[1]]
    )
    np.testing.assert_allclose(mixed, [[-2.0, 10.0]])

    # Restoring a pickled state saved without _min_half_size recomputes it
    state = dict(space.__dict__)
    del state["_min_half_size"]
    restored = ContinuousSpace.__new__(ContinuousSpace)
    restored.__setstate__(state)
    assert restored._min_half_size == 5.0
    np.testing.assert_allclose(
        restored.calculate_difference_vector(
            [1.0, 10.0], agents=[restored.active_agents[0]]
        ),
        [[1.0, 2.0]],
    )
