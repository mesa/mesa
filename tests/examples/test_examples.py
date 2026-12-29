# noqa: D100
import copy
import gc
import importlib
import math
import random
import subprocess
import sys
import weakref

import numpy as np
import pytest

from mesa.examples import (
    BoidFlockers,
    BoltzmannWealth,
    ConwaysGameOfLife,
    EpsteinCivilViolence,
    MultiLevelAllianceModel,
    PdGrid,
    Schelling,
    SugarscapeG1mt,
    TransitSystem,
    VirusOnNetwork,
    WolfSheep,
)
from mesa.examples.advanced.alliance_formation.model import AllianceScenario
from mesa.examples.advanced.epstein_civil_violence.agents import (
    Citizen,
    CitizenState,
    Cop,
)
from mesa.examples.advanced.epstein_civil_violence.model import EpsteinScenario
from mesa.examples.advanced.pd_grid.model import PrisonersDilemmaScenario
from mesa.examples.advanced.sugarscape_g1mt.model import SugarScapeScenario
from mesa.examples.advanced.wolf_sheep.agents import GrassPatch, Sheep, Wolf
from mesa.examples.advanced.wolf_sheep.model import WolfSheepScenario
from mesa.examples.basic.boid_flockers.model import BoidsScenario
from mesa.examples.basic.boltzmann_wealth_model.model import BoltzmannScenario
from mesa.examples.basic.schelling.model import SchellingScenario
from mesa.examples.experimental.tram_model.model import TramScenario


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


def test_boltzmann_wealth_legend_matches_agent_colors():
    """The Wealth legend reads the values the agents are colored by."""
    from mesa.examples.basic.boltzmann_wealth_model import app  # noqa: PLC0415

    spec = app.renderer.canvas.to_dict()
    colorbar, agents = spec["layer"][-1]["layer"]
    assert colorbar["encoding"]["fill"]["legend"]["title"] == "Wealth"
    assert colorbar["encoding"]["fill"]["field"] == agents["encoding"]["fill"]["field"]
    # Nothing is added to the whole chart, so the grid layer keeps its lines
    assert "encoding" not in spec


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

    _model = Schelling()
    model = Schelling(scenario=SchellingScenario(rng=42))
    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_schelling_stops_when_everyone_is_happy():  # noqa: D103
    model = Schelling(scenario=SchellingScenario(rng=42, homophily=0.0))

    model.run_for(10)

    assert model.stopped
    assert model.time == 1.0
    assert model.happy == len(model.agents)


def test_schelling_homophily_slider_aligns_with_default():
    """The Homophily slider default matches the scenario default and step grid."""
    from mesa.examples.basic.schelling import app  # noqa: PLC0415

    slider = app.model_params["homophily"]
    assert slider.value == SchellingScenario.homophily
    steps = (slider.value - slider.min) / slider.step
    assert math.isclose(steps, round(steps), abs_tol=1e-9)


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
        model.run_for(1)
        for agent in susceptible:
            if agent.state is not State.SUSCEPTIBLE:
                assert any(n in infected for n in agent.cell.neighborhood.agents)


def test_boid_flockers():  # noqa: D103
    from mesa.examples.basic.boid_flockers import app  # noqa: PLC0415

    app.page  # noqa: B018

    _model = BoidFlockers()

    model = BoidFlockers(scenario=BoidsScenario(rng=42))
    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_importing_examples_leaves_sys_path_alone(tmp_path):
    """Importing mesa.examples does not add folders to sys.path."""
    code = (
        "import sys; before = list(sys.path); import mesa.examples; "
        "print(sys.path == before)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "True"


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


def test_pd_grid_first_step_copies_best_neighbor():
    """The first strategy update should follow the starting moves' payoffs."""
    model = PdGrid(
        scenario=PrisonersDilemmaScenario(
            rng=7, width=10, height=10, activation_order="Simultaneous"
        )
    )
    start = {agent: agent.move for agent in model.agents}

    def payoff(agent):
        return sum(
            model.payoff[(start[agent], start[other])]
            for other in agent.cell.neighborhood.agents
        )

    model.run_for(1)

    for agent in model.agents:
        players = [*agent.cell.neighborhood.agents, agent]
        best = max(payoff(player) for player in players)
        best_moves = {start[p] for p in players if payoff(p) == best}
        assert agent.move in best_moves


def test_pd_grid_shows_cooperation_by_default():
    """With the default parameters, cooperation spreads over most of the grid."""
    model = PdGrid(scenario=PrisonersDilemmaScenario(rng=42))
    model.run_for(40)

    cooperating = model.datacollector.get_model_vars_dataframe()["Cooperating_Agents"]
    assert cooperating.iloc[-1] > 0.5 * len(model.agents)


def test_pd_grid():  # noqa: D103
    from mesa.examples.advanced.pd_grid import app  # noqa: PLC0415

    app.page  # noqa: B018

    model = PdGrid(scenario=PrisonersDilemmaScenario(rng=42))
    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_pd_grid_app_draws_its_largest_grid():
    """The app draws the largest grid its sliders allow."""
    from mesa.examples.advanced.pd_grid import app  # noqa: PLC0415
    from mesa.visualization import SpaceRenderer  # noqa: PLC0415

    size = app.model_params["width"].max
    model = PdGrid(scenario=PrisonersDilemmaScenario(rng=42, width=size, height=size))
    renderer = SpaceRenderer(model, backend="altair")
    renderer.setup_agents(app.pd_agent_portrayal).render()

    spec = renderer.canvas.to_dict()
    agents = spec["datasets"][spec["layer"][-1]["data"]["name"]]
    assert len(agents) == size**2


def test_sugarscape_g1mt():  # noqa: D103
    from mesa.examples.advanced.sugarscape_g1mt import app  # noqa: PLC0415
    from mesa.examples.advanced.sugarscape_g1mt.model import (  # noqa: PLC0415
        SugarScapeScenario,
    )

    app.page  # noqa: B018

    model = SugarscapeG1mt(SugarScapeScenario(rng=42))
    sugar_max = model.sugar_distribution.max()
    spice_max = model.spice_distribution.max()
    assert app.property_layer_portrayal("sugar").vmax == sugar_max
    assert app.property_layer_portrayal("spice").vmax == spice_max

    spec = app.renderer.canvas.to_dict()
    domains = {
        sub["encoding"]["color"]["title"]: sub["encoding"]["color"]["scale"]["domain"]
        for sub in spec["layer"][0]["layer"]
    }
    assert domains == {"sugar": [0, sugar_max], "spice": [0, spice_max]}

    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_wolf_sheep():  # noqa: D103
    from mesa.examples.advanced.wolf_sheep import app  # noqa: PLC0415

    app.page  # noqa: B018

    _model = WolfSheep()

    model = WolfSheep(scenario=WolfSheepScenario(rng=42))
    ref = weakref.ref(model)

    model.run_for(10)
    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_wolf_sheep_app_draws_animals_at_their_position():
    """An animal is as far from the middle of its patch as it is in the meadow."""
    from mesa.examples.advanced.wolf_sheep import app  # noqa: PLC0415

    model = WolfSheep(scenario=WolfSheepScenario(rng=42))
    model.run_for(5)
    for animal in [*model.agents_by_type[Sheep], *model.agents_by_type[Wolf]]:
        portrayal = app.wolf_sheep_portrayal(animal)
        offset = np.subtract([portrayal.x, portrayal.y], animal.cell.coordinate)
        assert offset == pytest.approx(animal.position - animal.cell.position)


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
        model.run_for(1)
    df = model.datacollector.get_model_vars_dataframe()
    assert df.shape[0] == 11
    assert "Grass" not in df.columns
    assert "Wolves" in df.columns
    assert "Sheep" in df.columns


@pytest.mark.parametrize("grass_regrowth_time", [1, 2])
def test_wolf_sheep_initial_grass(grass_regrowth_time):
    """About half of the grass should start fully grown, whatever the regrowth time."""
    scenario = WolfSheepScenario(grass_regrowth_time=grass_regrowth_time, rng=42)
    grass = WolfSheep(scenario=scenario).agents_by_type[GrassPatch]
    share = len(grass.select(lambda a: a.fully_grown)) / len(grass)
    assert 0.45 < share < 0.55


def test_alliance_formation_model():  # noqa: D103
    from mesa.examples.advanced.alliance_formation import app  # noqa: PLC0415

    app.page  # noqa: B018

    model = MultiLevelAllianceModel(scenario=AllianceScenario(n=50, rng=42))
    ref = weakref.ref(model)

    model.run_for(10)
    assert len(model.agents) == len(model.network.nodes)

    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_tram_motion_between_events():
    """Sample each phase on a 100 m segment with a speed cap of 10 m/s."""
    scenario = TramScenario(
        n_stations=2,
        station_spacing=100,
        cruise_speed=10,
        acceleration_rate=2,
        deceleration_rate=2,
        rng=42,
    )
    model = TransitSystem(scenario=scenario)
    for time, position, speed in [
        (2.5, 6.25, 5),
        (7.5, 50, 10),
        (12.5, 93.75, 5),
        (15, 100, 0),
    ]:
        model.run_until(time)
        assert model.tram.position == pytest.approx(position)
        assert model.tram.speed == pytest.approx(speed)


def test_tram_model_reaches_every_stop_across_parameters():
    """The tram must stop exactly on each station for any app slider setting.

    On short segments the tram must start braking before it reaches cruise speed.
    """
    for cruise_speed, acceleration, deceleration, spacing in [
        (5.0, 2.0, 3.0, 200.0),
        (30.0, 2.0, 3.0, 200.0),
        (15.0, 0.5, 0.5, 100.0),
        (15.0, 5.0, 0.5, 100.0),
        (30.0, 0.5, 0.5, 100.0),
    ]:
        scenario = TramScenario(
            n_stations=4,
            station_spacing=spacing,
            cruise_speed=cruise_speed,
            acceleration_rate=acceleration,
            deceleration_rate=deceleration,
        )
        model = TransitSystem(scenario=scenario)
        model.run_until(5000.0)

        assert model.tram.route_complete
        assert model.tram.position == pytest.approx(model.route[-1])
        assert model.tram.speed == pytest.approx(0.0)

        peak = model.datacollector.get_model_vars_dataframe()["Speed"].max()
        assert peak <= cruise_speed + 1e-9


def agent_states(model):
    """Return the simple attributes of every agent, to compare two models."""
    simple = (int, float, str, bool, tuple)
    return sorted(
        (
            type(agent).__name__,
            agent.unique_id,
            tuple(
                sorted(
                    (name, value)
                    for name, value in vars(agent).items()
                    if isinstance(value, simple) and not name.startswith("_")
                )
            ),
        )
        for agent in model.agents
    )


def test_alliance_formation_deepcopy_behaves_like_the_original():
    """A deep-copied model, including its meta-agents, continues identically."""
    model = MultiLevelAllianceModel(scenario=AllianceScenario(rng=42))
    model.run_for(5)

    clone = copy.deepcopy(model)
    assert agent_states(clone) == agent_states(model)

    for _ in range(5):
        model.run_for(1)
        clone.run_for(1)

    assert clone.time == model.time
    assert clone.random.getstate() == model.random.getstate()
    assert agent_states(clone) == agent_states(model)


def test_tram_model():  # noqa: D103
    from mesa.examples.experimental.tram_model import app  # noqa: PLC0415

    app.page  # noqa: B018

    scenario = TramScenario(n_stations=4, station_spacing=200.0, rng=42)
    model = TransitSystem(scenario=scenario)
    ref = weakref.ref(model)

    model.run_until(500.0)

    # Every station is reached exactly, and the tram ends the route at rest.
    assert model.tram.route_complete
    assert model.tram.position == pytest.approx(model.route[-1])
    assert model.tram.speed == pytest.approx(0.0)

    df = model.datacollector.get_model_vars_dataframe()
    assert list(df.columns) == ["Position", "Speed", "Acceleration"]
    assert df["Speed"].max() <= scenario.cruise_speed + 1e-9

    recorded = model.recorder.datasets["tram_data"].to_pandas()
    assert list(recorded.columns) == [
        "time",
        "unique_id",
        "position",
        "speed",
        "acceleration",
    ]
    assert (recorded["unique_id"] == model.tram.unique_id).all()
    assert recorded["position"].iloc[-1] == pytest.approx(model.route[-1])

    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None


def test_epstein_defaults_show_outbursts():
    """The default parameters should give outbursts of rebellion that die down."""
    model = EpsteinCivilViolence(scenario=EpsteinScenario(rng=42))
    model.run_for(60)

    active = model.datacollector.get_model_vars_dataframe()["active"][20:]
    assert active.max() > 40
    assert active.min() < 10


def test_epstein_arrest_probability_floors_cop_ratio():
    """With more actives than cops in view, the estimated arrest probability is 0."""
    model = EpsteinCivilViolence(scenario=EpsteinScenario(rng=42))
    citizen, *others = model.agents_by_type[Citizen]
    cops = list(model.agents_by_type[Cop])[:2]
    for other in others[:2]:
        other.state = CitizenState.ACTIVE

    # 2 cops and 3 actives, the citizen included
    citizen.update_estimated_arrest_probability(cops + others[:2])

    assert citizen.arrest_probability == 0


@pytest.mark.parametrize("max_iters", [10, 100])
def test_epstein_max_iterations(max_iters):
    """The model should stop at the configured maximum iteration."""
    model = EpsteinCivilViolence(
        width=10,
        height=10,
        scenario=EpsteinScenario(rng=42, max_iters=max_iters),
    )

    model.run_until(max_iters)

    assert model.time == max_iters
    assert model.stopped
    assert len(model.datacollector.get_model_vars_dataframe()) == max_iters + 1


def test_epstein_movement_off_keeps_agents_in_place():
    """With movement off, no agent changes cell during a step."""
    model = EpsteinCivilViolence(
        width=10,
        height=10,
        scenario=EpsteinScenario(rng=42, movement=False),
    )
    cells = {agent.unique_id: agent.cell for agent in model.agents}

    model.run_for(1)

    assert {agent.unique_id: agent.cell for agent in model.agents} == cells


def test_epstein_citizen_without_an_empty_cell_stays_put():
    """A citizen with no empty cell in view does not move."""
    model = EpsteinCivilViolence(
        width=3,
        height=3,
        scenario=EpsteinScenario(rng=42, citizen_density=0.5, cop_density=0.5),
    )
    citizen = next(iter(model.agents_by_type[Citizen]))
    start = citizen.cell
    neighborhood = start.get_neighborhood(radius=citizen.vision)
    assert sum(cell.is_empty for cell in neighborhood) == 0

    citizen.move(neighborhood)

    assert citizen.cell is start


@pytest.mark.parametrize("grass", [True, False])
def test_wolf_sheep_starvation_depends_on_grass(grass):
    """Sheep should only lose energy and starve when grass is enabled."""
    model = WolfSheep(
        scenario=WolfSheepScenario(rng=42, grass=grass, sheep_reproduce=0)
    )

    for patch in model.agents_by_type.get(GrassPatch, ()):
        patch.fully_grown = False

    sheep = next(iter(model.agents_by_type[Sheep]))
    sheep.energy.value = 0.5

    model.run_for(1)

    if grass:
        assert sheep not in model.agents
    else:
        assert sheep in model.agents
        assert sheep.energy.value == 0.5


def test_wolf_sheep_reproduction_without_grass():
    """Sheep can reproduce without grass regardless of their energy."""
    model = WolfSheep(
        scenario=WolfSheepScenario(rng=42, grass=False, sheep_reproduce=1)
    )

    sheep = next(iter(model.agents_by_type[Sheep]))
    sheep.energy.value = 0.5
    population = len(model.agents_by_type[Sheep])

    sheep.step()

    assert sheep in model.agents
    assert len(model.agents_by_type[Sheep]) == population + 1


@pytest.mark.parametrize("population", [200, 500])
def test_sugarscape_unique_initial_locations(population):
    """Traders should start on distinct cells."""
    model = SugarscapeG1mt(SugarScapeScenario(rng=42, initial_population=population))

    assert len(model.agents) == population
    assert len({agent.cell for agent in model.agents}) == population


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


def test_wolf_sheep_rectangular():
    """Width and height should map to the x and y axes of the grid and meadow."""
    model = WolfSheep(scenario=WolfSheepScenario(width=30, height=10, rng=1))

    assert tuple(model.grid.dimensions) == (30, 10)
    assert model.meadow.dimensions.tolist() == [[0, 30], [0, 10]]


@pytest.mark.parametrize(
    ("resources_a", "resources_b", "expected_trades"),
    [
        ((1000, 4000), (4000, 1000), 1500),
        ((4000, 1000), (1000, 4000), 1500),
        ((1, 3), (3, 1), 1),
        ((3, 1), (1, 3), 1),
        ((10, 10), (20, 20), 0),
        ((10, 11), (11, 10), 0),
        ((11, 10), (10, 11), 0),
    ],
)
def test_sugarscape_trade_until_equilibrium(resources_a, resources_b, expected_trades):
    """Preserve trade direction, stopping rules and resource conservation."""
    model = SugarscapeG1mt(
        SugarScapeScenario(
            rng=42,
            initial_population=2,
            metabolism_min=1,
            metabolism_max=1,
        )
    )
    a, b = list(model.agents)
    a.sugar, a.spice = resources_a
    b.sugar, b.spice = resources_b

    total_sugar = a.sugar + b.sugar
    total_spice = a.spice + b.spice
    welfare_a = a.calculate_welfare(a.sugar, a.spice)
    welfare_b = b.calculate_welfare(b.sugar, b.spice)

    a.trade(b)

    if expected_trades:
        assert a.calculate_welfare(a.sugar, a.spice) > welfare_a
        assert b.calculate_welfare(b.sugar, b.spice) > welfare_b
        assert a.calculate_MRS(a.sugar, a.spice) == pytest.approx(
            b.calculate_MRS(b.sugar, b.spice)
        )

    assert len(a.prices) == expected_trades
    assert a.trade_partners == [b.unique_id] * expected_trades
    assert a.sugar + b.sugar == total_sugar
    assert a.spice + b.spice == total_spice


def test_sugarscape_trader_stays_on_best_current_cell():
    """Traders consider their current cell when moving and prefer staying on ties."""
    model = SugarscapeG1mt(
        SugarScapeScenario(
            rng=42,
            initial_population=1,
            vision_min=1,
            vision_max=1,
            metabolism_min=1,
            metabolism_max=1,
        )
    )
    trader = next(iter(model.agents))
    current_cell = trader.cell

    # Strictly richer current cell -> trader stays put.
    current_cell.sugar = 10
    current_cell.spice = 10
    for neighbor in current_cell.neighborhood:
        neighbor.sugar = 0
        neighbor.spice = 0

    trader.move()
    assert trader.cell is current_cell

    # Equal welfare with a neighbor -> distance 0 tie-breaker keeps trader in place.
    for neighbor in current_cell.neighborhood:
        neighbor.sugar = 10
        neighbor.spice = 10

    trader.move()
    assert trader.cell is current_cell


def test_sugarscape_trader_moves_to_best_empty_neighbor_skipping_occupied():
    """Traders move to the richest empty neighbor and skip richer occupied ones."""
    model = SugarscapeG1mt(
        SugarScapeScenario(
            rng=42,
            initial_population=2,
            vision_min=1,
            vision_max=1,
            metabolism_min=1,
            metabolism_max=1,
        )
    )
    trader, blocker = list(model.agents)
    current_cell = trader.cell
    neighbors = list(current_cell.neighborhood)
    occupied_neighbor, best_empty_neighbor = neighbors[0], neighbors[1]

    blocker.cell = occupied_neighbor

    current_cell.sugar = 1
    current_cell.spice = 1
    for neighbor in neighbors:
        neighbor.sugar = 0
        neighbor.spice = 0

    best_empty_neighbor.sugar = 5
    best_empty_neighbor.spice = 5
    occupied_neighbor.sugar = 20
    occupied_neighbor.spice = 20

    trader.move()
    assert trader.cell is best_empty_neighbor


def test_sugarscape_traders_move_only_in_cardinal_directions():
    """Traders should only move along the four principal lattice directions."""
    model = SugarscapeG1mt(SugarScapeScenario(rng=42))
    start = {agent.unique_id: agent.cell.coordinate for agent in model.agents}

    model.run_for(1)

    assert all(
        start[agent.unique_id][0] == agent.cell.coordinate[0]
        or start[agent.unique_id][1] == agent.cell.coordinate[1]
        for agent in model.agents
    )


def test_sugarscape_trader_can_move_beyond_one_cell():
    """Traders should consider cells as far away as their vision permits."""
    model = SugarscapeG1mt(
        SugarScapeScenario(
            rng=42,
            initial_population=1,
            vision_min=3,
            vision_max=3,
            metabolism_min=1,
            metabolism_max=1,
        )
    )
    trader = next(iter(model.agents))
    trader.cell = model.grid[25, 25]

    for cell in model.grid.all_cells.cells:
        cell.sugar = 0
        cell.spice = 0
    destination = model.grid[28, 25]
    destination.sugar = 20
    destination.spice = 20

    trader.move()

    assert trader.cell is destination


def test_sugarscape_trader_stops_at_grid_boundary():
    """Non-toroidal movement should stop when a cardinal direction ends."""
    model = SugarscapeG1mt(
        SugarScapeScenario(
            rng=42,
            initial_population=1,
            vision_min=51,
            vision_max=51,
            metabolism_min=1,
            metabolism_max=1,
        )
    )
    trader = next(iter(model.agents))
    current_cell = model.grid[0, 0]
    trader.cell = current_cell

    for cell in model.grid.all_cells.cells:
        cell.sugar = 0
        cell.spice = 0
    opposite_edge = model.grid[49, 0]
    opposite_edge.sugar = 20
    opposite_edge.spice = 20

    trader.move()

    assert trader.cell is opposite_edge


@pytest.mark.parametrize(
    ("app_module", "model_name"),
    [
        ("mesa.examples.basic.boltzmann_wealth_model.app", "model"),
        ("mesa.examples.basic.boid_flockers.app", "model"),
        ("mesa.examples.basic.conways_game_of_life.app", "model1"),
        ("mesa.examples.basic.schelling.app", "model1"),
        ("mesa.examples.basic.virus_on_network.app", "model1"),
        ("mesa.examples.advanced.alliance_formation.app", "model"),
        ("mesa.examples.advanced.epstein_civil_violence.app", "epstein_model"),
        ("mesa.examples.advanced.pd_grid.app", "initial_model"),
        ("mesa.examples.advanced.sugarscape_g1mt.app", "model"),
        ("mesa.examples.advanced.wolf_sheep.app", "model"),
        ("mesa.examples.experimental.tram_model.app", "model"),
    ],
)
def test_app_starts_with_the_model_its_controls_show(app_module, model_name):
    """Reset with untouched controls builds the same model the app started with."""
    from mesa.visualization.solara_viz import (  # noqa: PLC0415
        _build_model_init_kwargs,
        split_model_params,
    )

    app = importlib.import_module(app_module)
    model = getattr(app, model_name)
    user_params, fixed_params = split_model_params(app.model_params)
    controls = {**fixed_params, **{k: v.get("value") for k, v in user_params.items()}}
    reset = type(model)(
        **_build_model_init_kwargs(
            model,
            controls,
            add_scenario_when_empty=True,
            require_model_accepts_scenario=True,
        )
    )

    assert dict(model.scenario) == dict(reset.scenario)
    assert model.scenario.seed_sequence.entropy == reset.scenario.seed_sequence.entropy


def test_sugarscape_price_is_nan_without_trades():
    """With trading off there are no prices, so the price is NaN, not -1."""
    model = SugarscapeG1mt(scenario=SugarScapeScenario(rng=42, enable_trade=False))
    model.run_for(3)
    prices = model.datacollector.get_model_vars_dataframe()["Price"]
    assert prices.isna().all()
