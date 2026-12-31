# noqa: D100
import gc
import math
import random
import weakref

import numpy as np
import pytest
import solara

from mesa.examples import (
    BoidFlockers,
    BoltzmannWealth,
    ConwaysGameOfLife,
    EpsteinCivilViolence,
    MultiLevelAllianceModel,
    PdGrid,
    Schelling,
    SugarscapeG1mt,
    VirusOnNetwork,
    WolfSheep,
)
from mesa.examples.advanced.wolf_sheep.agents import GrassPatch, Sheep, Wolf
from mesa.examples.advanced.wolf_sheep.model import WolfSheepScenario
from mesa.examples.basic.boid_flockers.model import BoidsScenario
from mesa.examples.basic.boltzmann_wealth_model.model import BoltzmannScenario
from mesa.examples.basic.schelling.model import SchellingScenario


def test_boltzmann_model():  # noqa: D103
    from mesa.examples.basic.boltzmann_wealth_model import app  # noqa: PLC0415

    app.page  # noqa: B018

    model = BoltzmannWealth(scenario=BoltzmannScenario(rng=42))
    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()  # this seems to be needed

    del model
    gc.collect()
    assert ref() is None


def test_boltzmann_model_init_variants():  # noqa: D103
    model = BoltzmannWealth()
    assert model.num_agents == 100
    assert model.grid.width == 10
    assert model.grid.height == 10

    model = BoltzmannWealth(scenario=BoltzmannScenario(rng=123))
    assert model.num_agents == 100
    assert model.grid.width == 10
    assert model.grid.height == 10

    scenario = BoltzmannScenario(n=7, width=8, height=9)
    model = BoltzmannWealth(scenario=scenario)
    assert model.num_agents == 7
    assert model.grid.width == 8
    assert model.grid.height == 9


def test_conways_game_model():  # noqa: D103
    from mesa.examples.basic.conways_game_of_life import app  # noqa: PLC0415

    app.page  # noqa: B018

    model = ConwaysGameOfLife(rng=42)
    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_schelling_model():  # noqa: D103
    from mesa.examples.basic.schelling import app  # noqa: PLC0415

    app.page  # noqa: B018

    _model = Schelling(scenario=None)
    model = Schelling(scenario=SchellingScenario(rng=42))
    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_virus_on_network():  # noqa: D103
    from mesa.examples.basic.virus_on_network import app  # noqa: PLC0415

    app.page  # noqa: B018

    model = VirusOnNetwork(rng=42)
    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_virus_on_network_reproducibility():
    """The model RNG controls both the network and the collected trajectory."""
    global_state = random.getstate()
    try:
        random.seed(1)
        first = VirusOnNetwork(num_nodes=30, avg_node_degree=4, rng=123)
        random.seed(2)
        second = VirusOnNetwork(num_nodes=30, avg_node_degree=4, rng=123)
    finally:
        random.setstate(global_state)

    assert set(first.grid.G.edges()) == set(second.grid.G.edges())

    first.run_for(10)
    second.run_for(10)
    assert first.datacollector.get_model_vars_dataframe().equals(
        second.datacollector.get_model_vars_dataframe()
    )


def test_virus_on_network_spreads_from_start_of_tick():
    """A new infection only spreads from the next tick on.

    Every agent infected during a tick has a neighbour that was infected at the
    start of it. See https://github.com/mesa/mesa/issues/4387.
    """
    from mesa.examples.basic.virus_on_network.agents import State  # noqa: PLC0415

    model = VirusOnNetwork(
        num_nodes=100, avg_node_degree=4, virus_spread_chance=0.8, rng=1
    )
    for _ in range(10):
        infected = {a for a in model.agents if a.state is State.INFECTED}
        susceptible = {a for a in model.agents if a.state is State.SUSCEPTIBLE}
        model.step()
        for agent in susceptible:
            if agent.state is not State.SUSCEPTIBLE:
                assert any(n in infected for n in agent.cell.neighborhood.agents)


def test_boid_flockers():  # noqa: D103
    from mesa.examples.basic.boid_flockers import app  # noqa: PLC0415

    app.page  # noqa: B018

    _model = BoidFlockers(scenario=None)

    model = BoidFlockers(scenario=BoidsScenario(rng=42))
    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_boid_initial_headings():
    """Each boid faces its travel direction before the first simulation step."""
    model = BoidFlockers(scenario=BoidsScenario(rng=42, population_size=4))
    for boid in model.agents:
        dx, dy = boid.direction
        assert boid.angle == pytest.approx(math.degrees(math.atan2(dy, dx)))


def test_boid_average_heading():
    """Initial directions have unit length and their mean gives the flock heading."""
    model = BoidFlockers(scenario=BoidsScenario(rng=42, population_size=3))
    directions = np.array([boid.direction for boid in model.agents])
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1)

    dx, dy = directions.mean(axis=0)
    assert model.average_heading == pytest.approx(math.atan2(dy, dx))

    for boid in model.agents:
        boid.direction[:] = (0, 0)
    model.update_average_heading()
    assert model.average_heading == 0


def test_boid_isolated_boids_move_at_configured_speed():
    """Boids without neighbors travel exactly `speed` units per step."""
    model = BoidFlockers(
        scenario=BoidsScenario(rng=42, population_size=100, vision=10, speed=5)
    )
    start = {boid.unique_id: boid.position.copy() for boid in model.agents}
    model.run_for(1)

    size = model.space.size
    for boid in model.agents:
        delta = boid.position - start[boid.unique_id]
        delta = (delta + size / 2) % size - size / 2  # undo torus wrapping
        assert np.linalg.norm(delta) == pytest.approx(boid.speed)


def test_epstein():  # noqa: D103
    from mesa.examples.advanced.epstein_civil_violence import app  # noqa: PLC0415

    app.page  # noqa: B018

    model = EpsteinCivilViolence()
    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_pd_grid():  # noqa: D103
    from mesa.examples.advanced.pd_grid import app  # noqa: PLC0415

    app.page  # noqa: B018

    model = PdGrid(rng=42)
    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_sugarscape_g1mt():  # noqa: D103
    from mesa.examples.advanced.sugarscape_g1mt import app  # noqa: PLC0415

    app.page  # noqa: B018

    model = SugarscapeG1mt(rng=42)
    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_wolf_sheep():  # noqa: D103
    from mesa.examples.advanced.wolf_sheep import app  # noqa: PLC0415

    app.page  # noqa: B018

    _model = WolfSheep(scenario=None)

    model = WolfSheep(scenario=WolfSheepScenario(rng=42))
    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_wolf_sheep_defaults_coexist():
    """Wolves and sheep should both survive with the default parameters."""
    model = WolfSheep(scenario=WolfSheepScenario(rng=42))
    model.run_for(100)

    assert len(model.agents_by_type[Sheep]) > 0
    assert len(model.agents_by_type[Wolf]) > 0


def test_wolf_sheep_grass_disabled():
    """Regression test for #3597: grass=False must not raise StopIteration."""
    model = WolfSheep(scenario=WolfSheepScenario(grass=False, rng=42))
    for _ in range(10):
        model.step()
    df = model.datacollector.get_model_vars_dataframe()
    assert df.shape[0] == 11
    assert "Grass" not in df.columns
    assert "Wolves" in df.columns
    assert "Sheep" in df.columns


@pytest.mark.filterwarnings("ignore:The plot of .* reads a DataCollector:FutureWarning")
@pytest.mark.parametrize("grass", [False, True])
def test_wolf_sheep_app_plots_with_and_without_grass(grass):
    """The app only plots Grass when the model collects it."""
    from mesa.examples.advanced.wolf_sheep import app  # noqa: PLC0415

    model = WolfSheep(scenario=WolfSheepScenario(grass=grass, rng=42))
    _, rc = solara.render(app.lineplot_component(model), handle_error=False)
    rc.close()


def test_alliance_formation_model():  # noqa: D103
    from mesa.examples.advanced.alliance_formation import app  # noqa: PLC0415

    app.page  # noqa: B018

    model = MultiLevelAllianceModel(50, rng=42)
    ref = weakref.ref(model)

    model.run_for(10)
    assert len(model.agents) == len(model.network.nodes)

    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("grass", [True, False])
def test_wolf_sheep_starvation_depends_on_grass(grass):
    """Sheep should only lose energy and starve when grass is enabled."""
    model = WolfSheep(
        scenario=WolfSheepScenario(rng=42, grass=grass, sheep_reproduce=0)
    )

    for patch in model.agents_by_type.get(GrassPatch, ()):
        patch.fully_grown = False

    sheep = next(iter(model.agents_by_type[Sheep]))
    sheep.energy = 0.5

    sheep.step()

    if grass:
        assert sheep not in model.agents
    else:
        assert sheep in model.agents
        assert sheep.energy == 0.5


def test_wolf_sheep_reproduction_without_grass():
    """Sheep can reproduce without grass regardless of their energy."""
    model = WolfSheep(
        scenario=WolfSheepScenario(rng=42, grass=False, sheep_reproduce=1)
    )

    sheep = next(iter(model.agents_by_type[Sheep]))
    sheep.energy = 0.5
    population = len(model.agents_by_type[Sheep])

    sheep.step()

    assert sheep in model.agents
    assert len(model.agents_by_type[Sheep]) == population + 1


@pytest.mark.parametrize(
    ("num_nodes", "avg_degree"),
    [(10, 8), (10, 3), (30, 4)],
)
def test_virus_on_network_expected_degree(mocker, num_nodes, avg_degree):
    """Network generation should target the requested expected degree."""
    import networkx as nx  # noqa: PLC0415

    graph_generator = mocker.spy(nx, "erdos_renyi_graph")

    VirusOnNetwork(
        num_nodes=num_nodes,
        avg_node_degree=avg_degree,
        rng=42,
    )

    probability = graph_generator.call_args.kwargs["p"]
    assert (num_nodes - 1) * probability == pytest.approx(avg_degree)


def test_virus_on_network_single_node():
    """A single-node network has no possible edges."""
    model = VirusOnNetwork(num_nodes=1, rng=42)

    assert model.grid.G.number_of_nodes() == 1
    assert model.grid.G.number_of_edges() == 0
