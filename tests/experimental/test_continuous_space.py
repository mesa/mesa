"""Tests for continuous space."""

import pickle
from unittest.mock import patch

import numpy as np
import pytest

from mesa import Model
from mesa.agent import AgentSet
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
    assert space.in_bounds([0.5, -0.5])
    assert not space.in_bounds([-0.5, -0.5])
    assert not space.in_bounds([1.5, -0.5])
    assert not space.in_bounds([0.5, 0.5])
    assert not space.in_bounds([0.5, -1.5])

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
    assert space.in_bounds([1, -1, 0])
    assert not space.in_bounds([-0.5, -1, 0])
    assert not space.in_bounds([2.5, -1, 0])
    assert not space.in_bounds([1, 0.5, 0])
    assert not space.in_bounds([1, -2.5, 0])
    assert not space.in_bounds([1, -1, -3])
    assert not space.in_bounds([1, -1, 3])
    assert not space.in_bounds([-0.5, -1, 3])
    assert not space.in_bounds([1, 0.5, 3])


def test_continuous_agent():
    """Test ContinuousSpaceAgent class."""
    model = Model(rng=42)

    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=False, random=model.random)

    for _ in range(10):
        agent = ContinuousSpaceAgent(space, model)
        position = [agent.random.random(), agent.random.random()]
        agent.position = position
        agent.coordinate = position

    assert space.agent_positions.shape == (10, 2)
    for agent in space.agents:
        a = agent.position
        b = space._agent_positions[agent._mesa_index]
        assert np.all(a == b)
        assert np.all(agent.position == agent.coordinate)

    # add more agents, triggering a resizeing of the array
    for _ in range(100):
        agent = ContinuousSpaceAgent(space, model)
        position = [agent.random.random(), agent.random.random()]
        agent.position = position
        agent.coordinate = position

    assert space.agent_positions.shape == (110, 2)
    for agent in space.agents:
        a = agent.position
        b = space._agent_positions[agent._mesa_index]
        assert np.all(a == b)
        assert np.all(agent.position == agent.coordinate)

    # remove all agents and check if the view is updated throughout correctly
    for i, agent in enumerate(space.agents):
        assert np.all(
            agent.position == agent.coordinate
        )  ## check if updates of indices is correctly done
        agent.remove()
        assert space.agent_positions.shape == (110 - 1 - i, 2)

    model = Model(rng=42)

    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=True, random=model.random)
    agent = ContinuousSpaceAgent(space, model)
    agent.position = [1.1, 1.1]
    assert np.allclose(agent.position, [0.1, 0.1])

    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=False, random=model.random)
    agent = ContinuousSpaceAgent(space, model)
    with pytest.raises(ValueError):
        agent.position = [1.1, 1.1]


def test_continous_space_calculate_distances():
    """Test ContinuousSpace.distance method."""
    # non torus
    model = Model(rng=42)
    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=False, random=model.random)

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.1, 0.1]

    distances, agents = space.calculate_distances([0.1, 0.9])
    assert np.all(
        distances
        == [
            0.8,
        ]
    )
    assert np.all(
        agents
        == [
            agent,
        ]
    )

    distances, agents = space.calculate_distances([0.9, 0.1])
    assert np.all(
        distances
        == [
            0.8,
        ]
    )
    assert np.all(
        agents
        == [
            agent,
        ]
    )

    # torus
    model = Model(rng=42)
    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=True, random=model.random)

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.1, 0.1]

    distances, agents = space.calculate_distances([0.1, 0.9])
    assert np.all(
        np.isclose(
            distances,
            [
                0.2,
            ],
        )
    )
    assert np.all(
        agents
        == [
            agent,
        ]
    )

    distances, agents = space.calculate_distances([0.9, 0.1])
    assert np.all(
        np.isclose(
            distances,
            [
                0.2,
            ],
        )
    )
    assert np.all(
        agents
        == [
            agent,
        ]
    )

    distances, agents = space.calculate_distances([0.9, 0.9])
    assert np.all(
        np.isclose(
            distances,
            [
                0.2 * 2**0.5,
            ],
        )
    )
    assert np.all(
        agents
        == [
            agent,
        ]
    )

    distances, agents = space.calculate_distances(
        [0.9, 0.9],
        agents=[
            agent,
        ],
    )
    assert np.all(
        np.isclose(
            distances,
            [
                0.2 * 2**0.5,
            ],
        )
    )
    assert np.all(
        agents
        == [
            agent,
        ]
    )


def test_agent_position_invalid_dimensions():
    """Verify that setting an agent's position with mismatched dimensions raises a ValueError.

    Initializes a 2D ContinuousSpace and assigns a 1D NumPy array to the
    ContinuousSpaceAgent's position attribute. Confirms that the dimension
    mismatch triggers a ValueError.
    """
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)

    agent = ContinuousSpaceAgent(space, model)

    with pytest.raises(ValueError):
        agent.position = np.array([5.0])


@pytest.mark.parametrize("torus", [False, True])
@pytest.mark.parametrize("point", [[np.nan, 5.0], [5.0, np.inf], [-np.inf, 5.0]])
def test_agent_position_rejects_nan_and_inf(torus, point):
    """NaN or infinite coordinates raise in bounded and torus spaces; nothing moves."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)
    agent = ContinuousSpaceAgent(space, model)
    agent.position = [3.0, 3.0]

    with pytest.raises(ValueError, match="NaN or infinite"):
        agent.position = point
    np.testing.assert_array_equal(agent.position, [3.0, 3.0])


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

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.1, 0.1]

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
        distances, _ = space.calculate_distances(point)
        assert np.allclose(distances, [0.2]), point
        assert np.all(distances <= max_distance), point

    for point in congruent_points:
        vector = space.calculate_difference_vector(point)
        assert np.allclose(vector, [0.2, 0.0]), point
        assert np.all(np.abs(vector) <= space.size / 2), point


def test_continuous_space_torus_agent_queries_skip_bounds_check():
    """Agents query with their own position, which is always inside the space.

    The bounds check is skipped for those queries, but not for other queries.
    """
    model = Model(rng=42)
    space = ContinuousSpace([[0, 1], [0, 1]], torus=True, random=model.random)
    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.1, 0.1]
    other = ContinuousSpaceAgent(space, model)
    other.position = [0.9, 0.1]

    with patch.object(space, "_wrap_point", wraps=space._wrap_point) as wrap_point:
        agents, distances = agent.get_neighbors_in_radius(radius=0.5)
        assert agents == [other]
        assert np.allclose(distances, [0.2])
        agents, distances = agent.get_nearest_neighbors(k=1)
        assert agents == [other]
        assert np.allclose(distances, [0.2])
        wrap_point.assert_not_called()

        space.get_agents_in_radius([0.1, 0.1], radius=0.5)
        space.get_k_nearest_agents([0.1, 0.1], k=1)
        assert wrap_point.call_count == 2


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
    agents = [ContinuousSpaceAgent(space, model) for _ in range(3)]
    agents[0].position = [1.0, 0.0]
    agents[1].position = [2.0, 0.0]
    agents[2].position = [4.0, 0.0]
    point = [0.0, 0.0]
    selected_agents = [agents[1], agents[0]]

    distances, returned_agents = space.calculate_distances(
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

    distances, agents = space.calculate_distances([0.0, 0.0], agents=(a for a in []))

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
    agent = ContinuousSpaceAgent(space, model)
    agent.position = [1.0, 0.0]
    supplied_agents = CountingIterable([agent])

    distances, returned_agents = space.calculate_distances(
        [0.0, 0.0], agents=supplied_agents
    )

    assert supplied_agents.iterations == 1
    assert returned_agents == [agent]
    np.testing.assert_allclose(distances, [1.0])


def test_calculate_distances_without_agents_returns_all_agents_in_order():
    """Omitting agents continues to return all space agents in insertion order."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    agents = [ContinuousSpaceAgent(space, model) for _ in range(2)]
    agents[0].position = [1.0, 0.0]
    agents[1].position = [2.0, 0.0]

    distances, returned_agents = space.calculate_distances([0.0, 0.0])

    assert returned_agents == agents
    np.testing.assert_allclose(distances, [1.0, 2.0])


def test_continous_space_difference_vector():
    """Test ContinuousSpace.get_difference_vector method."""
    # non torus
    model = Model(rng=42)
    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=False, random=model.random)

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.1, 0.1]

    vector = space.calculate_difference_vector([0.1, 0.9])
    assert np.all(vector == [0, -0.8])

    vector = space.calculate_difference_vector([0.9, 0.1])
    assert np.all(vector == [-0.8, 0])

    # torus
    model = Model(rng=42)
    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=True, random=model.random)

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.1, 0.1]

    vector = space.calculate_difference_vector([0.1, 0.9])
    assert np.allclose(vector, [0, 0.2])

    vector = space.calculate_difference_vector([0.9, 0.1])
    assert np.allclose(vector, [0.2, 0])

    vector = space.calculate_difference_vector([0.9, 0.9])
    assert np.allclose(vector, [0.2, 0.2])


def test_continuous_space_get_k_nearest_agents():  # noqa: D103
    # non torus
    model = Model(rng=42)
    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=False, random=model.random)

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.1, 0.1]

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.1, 0.9]

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.9, 0.1]

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.9, 0.9]

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.5, 0.5]

    agents, distances = space.get_k_nearest_agents([0.1, 0.1], k=1)
    assert len(agents) == 1
    assert np.allclose(
        distances,
        [
            0,
        ],
    )

    agents, distances = space.get_k_nearest_agents([0.5, 0.1], k=1)
    assert len(agents) == 1
    assert np.allclose(distances, [0.4, 0.4])

    agents, distances = space.get_k_nearest_agents([0.5, 0.1], k=2)
    assert len(agents) == 2
    assert np.allclose(distances, [0.4, 0.4])

    # torus
    model = Model(rng=42)
    dimensions = np.asarray([[0, 1], [0, 1]])
    space = ContinuousSpace(dimensions, torus=True, random=model.random)

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.1, 0.1]

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.9, 0.1]

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [0.9, 0.9]

    agents, distances = space.get_k_nearest_agents([0.0, 0.1], k=2)
    assert len(agents) == 2
    assert np.allclose(distances, [0.1, 0.1])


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
        agent = ContinuousSpaceAgent(space, model)
        agent.position = position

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
        agent = ContinuousSpaceAgent(space, model)
        agent.position = position

    agents, distances = space.get_agents_in_radius([0.0, 0.1], radius=0.1)
    assert len(agents) == 2
    assert np.allclose(distances, [0.1, 0.1])


def test_get_neighbor_methos():  # noqa: D103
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
        agent = ContinuousSpaceAgent(space, model)
        agent.position = position

    agent: ContinuousSpaceAgent = model.agents[-1]  # 0.5, 0.5
    agents, distances = agent.get_neighbors_in_radius(1)
    assert len(agents) == 4

    agents, distances = agent.get_neighbors_in_radius(0.1)
    assert len(agents) == 0

    agent: ContinuousSpaceAgent = model.agents[0]  # 0.1, 0.1
    agents, distances = agent.get_nearest_neighbors(k=2)
    assert len(agents) == 2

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
        agent = ContinuousSpaceAgent(space, model)
        agent.position = position

    agent: ContinuousSpaceAgent = model.agents[-1]  # 0.5, 0.5
    agents, distances = agent.get_neighbors_in_radius(1)
    assert len(agents) == 4

    agent: ContinuousSpaceAgent = model.agents[0]  # 0.1, 0.1
    agents, distances = agent.get_nearest_neighbors(k=2)
    assert len(agents) == 2
    assert np.allclose(distances, [0.2, 0.2])


def test_agent_removal_no_ghost_entries():
    """Test that removing an agent doesn't leave ghost entries in _index_to_agent.

    This test verifies the fix for the "Ghost Agent" bug where removing an agent
    from ContinuousSpace would leave stale entries in the internal _index_to_agent
    dictionary. The bug occurred because when agents were shifted to fill the gap
    left by a removed agent, the old index entry of the last shifted agent was not
    deleted.

    Regression test for GitHub issue #3029.
    """
    model = Model(rng=42)
    dimensions = np.asarray([[0, 10], [0, 10]])

    # Test 1: Remove middle agent
    space = ContinuousSpace(dimensions, torus=False, random=model.random)
    agents = []
    for i in range(3):
        agent = ContinuousSpaceAgent(space, model)
        agent.position = [float(i), float(i)]
        agents.append(agent)

    space._remove_agent(agents[1])
    assert len(space.active_agents) == 2
    assert len(space._index_to_agent) == 2

    for idx, agent in enumerate(space.active_agents):
        assert agent._mesa_index == idx
        assert space._index_to_agent[idx] == agent

    # Test 2: Remove last agent
    space = ContinuousSpace(dimensions, torus=False, random=model.random)
    agents = [ContinuousSpaceAgent(space, model) for _ in range(3)]
    for i, agent in enumerate(agents):
        agent.position = [float(i), float(i)]

    space._remove_agent(agents[2])
    assert len(space.active_agents) == 2
    assert len(space._index_to_agent) == 2

    # Test 3: Sequential removals
    space = ContinuousSpace(dimensions, torus=False, random=model.random)
    agents = [ContinuousSpaceAgent(space, model) for _ in range(5)]
    for i, agent in enumerate(agents):
        agent.position = [float(i), float(i)]

    space._remove_agent(agents[2])
    assert len(space.active_agents) == 4
    assert len(space._index_to_agent) == 4

    space._remove_agent(agents[0])
    assert len(space.active_agents) == 3
    assert len(space._index_to_agent) == 3

    for idx, agent in enumerate(space.active_agents):
        assert agent._mesa_index == idx
        assert space._index_to_agent[idx] == agent


def test_continuous_space_k_larger_than_population():
    """Test that k larger than population returns all agents with a warning."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)

    a1 = ContinuousSpaceAgent(space, model)
    a1.position = np.array([1.0, 1.0])

    a2 = ContinuousSpaceAgent(space, model)
    a2.position = np.array([9.0, 9.0])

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

    a = ContinuousSpaceAgent(space, model)
    a.position = np.array([1.0, 1.0])

    agents, dists = space.get_k_nearest_agents(np.array([5.0, 5.0]), k=0)

    assert agents == []
    assert len(dists) == 0


def test_get_nearest_neighbors_co_located_agents():
    """Test that co-located agents get exactly k neighbors, never themselves."""
    model = Model(rng=1)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    agents = [ContinuousSpaceAgent(space, model) for _ in range(5)]
    for agent in agents:
        agent.position = (5.0, 5.0)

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
    a1 = ContinuousSpaceAgent(space, model)
    a2 = ContinuousSpaceAgent(space, model)
    a1.position = (5.0, 5.0)
    a2.position = (5.0, 5.0)

    neighbors, dists = a2.get_nearest_neighbors(k=0)
    assert neighbors == []
    assert len(dists) == 0

    with pytest.warns(UserWarning, match=r"Requested k=2.*only 1 agent\(s\)"):
        neighbors, dists = a1.get_nearest_neighbors(k=2)
    assert neighbors == [a2]
    assert len(dists) == 1


def test_continuous_space_k_exact():
    """Test that exact k nearest agents are returned."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)

    agents_list = [ContinuousSpaceAgent(space, model) for _ in range(3)]
    positions = [
        np.array([1.0, 1.0]),
        np.array([2.0, 2.0]),
        np.array([9.0, 9.0]),
    ]

    for agent, pos in zip(agents_list, positions):
        agent.position = pos

    agents, dists = space.get_k_nearest_agents(np.array([0.0, 0.0]), k=2)

    assert len(agents) == 2
    assert len(dists) == 2


def test_continuous_space_generics():
    """Test PEP 695 generic typing preservation in ContinuousSpace."""

    class CustomAgent(ContinuousSpaceAgent):
        pass

    model = Model(rng=42)
    dimensions = np.asarray([[0, 10], [0, 10]])
    space = ContinuousSpace[CustomAgent](dimensions, torus=False, random=model.random)

    agent = CustomAgent(space, model)
    agent.position = [1.0, 1.0]

    # Verify return types statically & dynamically
    agents: AgentSet[CustomAgent] = space.agents
    assert len(agents) == 1
    assert isinstance(agents.to_list()[0], CustomAgent)

    in_radius, _ = space.get_agents_in_radius([1.0, 1.0], radius=2.0)
    assert len(in_radius) == 1
    assert isinstance(in_radius[0], CustomAgent)

    k_nearest, _ = space.get_k_nearest_agents([1.0, 1.0], k=1)
    assert len(k_nearest) == 1
    assert isinstance(k_nearest[0], CustomAgent)


def test_pickled_space_keeps_position_view():
    """After unpickling, positions written through agents must reach the space array."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    agent = ContinuousSpaceAgent(space, model)
    agent.position = [1.0, 1.0]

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

    agent = ContinuousSpaceAgent(space, model)
    agent.position = [5.0, 5.0]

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


@pytest.mark.parametrize("torus", [False, True])
def test_agent_without_position_is_not_a_neighbor(torus):
    """An agent that has no position yet has a NaN position and is in no query."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)

    a = ContinuousSpaceAgent(space, model)
    a.position = np.array([1.0, 1.0])
    c = ContinuousSpaceAgent(space, model)
    c.position = np.array([5.0, 5.0])
    unplaced = ContinuousSpaceAgent(space, model)

    assert np.isnan(unplaced.position).all()

    agents, _ = a.get_neighbors_in_radius(radius=100)
    assert agents == [c]

    # asking for more agents than are placed returns the placed ones, never
    # the unplaced agent or the asking agent
    with pytest.warns(UserWarning, match="only 1 agent"):
        agents, dists = a.get_nearest_neighbors(k=2)
    assert agents == [c]
    assert len(dists) == 1

    with pytest.warns(UserWarning, match="only 2 agent"):
        agents, _ = space.get_k_nearest_agents(a.position, k=3)
    assert set(agents) == {a, c}

    # an agent without a position asks and finds nobody, in either query
    agents, dists = unplaced.get_neighbors_in_radius(radius=100)
    assert agents == []
    assert len(dists) == 0
    agents, dists = unplaced.get_nearest_neighbors(k=3)
    assert agents == []
    assert len(dists) == 0

    # once it is placed, it takes part
    unplaced.position = np.array([2.0, 2.0])
    agents, _ = a.get_nearest_neighbors(k=1)
    assert agents == [unplaced]


def test_new_agent_does_not_inherit_position_of_removed_agent():
    """A new agent does not take the position row of an agent that was removed."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)

    c = ContinuousSpaceAgent(space, model)
    c.position = np.array([5.0, 5.0])
    b = ContinuousSpaceAgent(space, model)
    b.position = np.array([9.0, 9.0])
    b.remove()

    d = ContinuousSpaceAgent(space, model)
    assert np.isnan(d.position).all()
    agents, _ = c.get_neighbors_in_radius(radius=100)
    assert agents == []


def test_new_agents_beyond_initial_capacity_have_no_position():
    """Agents added after the position array has grown also start without a position."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], random=model.random, n_agents=2)

    placed = ContinuousSpaceAgent(space, model)
    placed.position = np.array([5.0, 5.0])
    unplaced = [ContinuousSpaceAgent(space, model) for _ in range(5)]

    assert space._agent_positions.shape[0] > 2
    assert all(np.isnan(agent.position).all() for agent in unplaced)
    agents, _ = space.get_agents_in_radius([5.0, 5.0], radius=100)
    assert agents == [placed]
