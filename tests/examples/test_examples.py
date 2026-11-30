# noqa: D100
import copy
import gc
import random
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
from mesa.examples.advanced.epstein_civil_violence.model import EpsteinScenario
from mesa.examples.advanced.pd_grid.model import PrisonersDilemmaScenario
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


@pytest.mark.parametrize("rng", [None, 42, np.random.default_rng(42)])
def test_epstein_scenario_keeps_generator(rng):
    """The example must not shadow Scenario's random generator."""
    scenario = EpsteinScenario(rng=rng)
    model = EpsteinCivilViolence(width=5, height=5, scenario=scenario)

    assert isinstance(scenario.rng, np.random.Generator)
    assert model.rng is scenario.rng
    assert "rng" not in dict(scenario)
    assert 0 <= model.rng.random() < 1


def test_epstein_scenario_replications():
    """Replications keep parameters and run with independent seeded streams."""
    scenario = EpsteinScenario(rng=42, legitimacy=0.5)
    replications = scenario.spawn_replications(2)
    repeated = EpsteinScenario(rng=42, legitimacy=0.5).spawn_replications(2)

    assert [rep.replication_id for rep in replications] == [0, 1]
    assert all(rep.scenario_id == scenario.scenario_id for rep in replications)
    draws = []
    for replication, expected in zip(replications, repeated, strict=True):
        assert replication.legitimacy == 0.5
        assert isinstance(replication.rng, np.random.Generator)
        assert replication.rng is not scenario.rng
        draw = replication.rng.random()
        assert draw == expected.rng.random()
        draws.append(draw)
        model = EpsteinCivilViolence(width=5, height=5, scenario=replication)
        model.step()
        assert model.time == 1
    assert draws[0] != draws[1]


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


def test_sugarscape_g1mt():  # noqa: D103
    from mesa.examples.advanced.sugarscape_g1mt import app  # noqa: PLC0415
    from mesa.examples.advanced.sugarscape_g1mt.model import (  # noqa: PLC0415
        SugarScapeScenario,
    )

    app.page  # noqa: B018

    model = SugarscapeG1mt(SugarScapeScenario(rng=42))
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


def test_tram_model_reaches_every_stop_across_parameters():
    """The tram must stop exactly on each station for any app slider setting.

    Guards two failures: a cruise speed the thresholds ignored, and a brake
    point computed from cruise speed that falls outside a short segment, so
    the rising threshold never fires and the tram runs away.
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

    recorded = model.recorder.get_table_dataframe("tram_data")
    assert list(recorded.columns) == [
        "unique_id",
        "position",
        "speed",
        "acceleration",
        "time",
    ]
    assert (recorded["unique_id"] == model.tram.unique_id).all()
    assert recorded["position"].iloc[-1] == pytest.approx(model.route[-1])

    model.remove_all_agents()

    del model
    gc.collect()
    assert ref() is None
