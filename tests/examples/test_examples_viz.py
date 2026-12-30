# noqa: D100
import base64

import playwright.sync_api
import pytest
import solara
from IPython.display import display

from mesa.examples import (
    BoidFlockers,
    BoltzmannWealth,
    ConwaysGameOfLife,
    EpsteinCivilViolence,
    PdGrid,
    Schelling,
    SugarscapeG1mt,
    VirusOnNetwork,
    WolfSheep,
)
from mesa.examples.advanced.pd_grid.model import PrisonersDilemmaScenario
from mesa.examples.advanced.wolf_sheep.app import lineplot_component
from mesa.examples.advanced.wolf_sheep.model import WolfSheepScenario
from mesa.examples.basic.boid_flockers.model import BoidsScenario
from mesa.examples.basic.boltzmann_wealth_model.model import BoltzmannScenario
from mesa.examples.basic.conways_game_of_life.model import GameOfLifeScenario
from mesa.examples.basic.schelling.model import SchellingScenario
from mesa.examples.basic.virus_on_network.model import VirusScenario
from mesa.visualization import Slider, SpaceRenderer
from mesa.visualization.components import AgentPortrayalStyle
from mesa.visualization.components.matplotlib_components import PlotMatplotlib
from mesa.visualization.solara_viz import SpaceRendererComponent, UserInputs


def space_component(model, agent_portrayal):
    """Render the model's space with a matplotlib SpaceRenderer."""
    renderer = SpaceRenderer(model).setup_agents(agent_portrayal).render()
    return SpaceRendererComponent(model, renderer)


def screenshot_newest_image(page: playwright.sync_api.Page, attempts: int = 3) -> bytes:
    """Take a screenshot of the newest image on the page.

    A re-render can replace the image while Playwright waits for it to be
    stable, which fails with "Element is not attached to the DOM". The newest
    image is then looked up again and the screenshot retaken.
    """
    page.wait_for_selector("img")  # buffer for rendering
    for _ in range(attempts - 1):
        try:
            return page.locator("img").last.screenshot()
        except playwright.sync_api.Error as e:
            if "not attached to the DOM" not in str(e):
                raise
    return page.locator("img").last.screenshot()


def run_model_test(
    model,
    agent_portrayal,
    solara_test,
    page_session: playwright.sync_api.Page,
    measure_config=None,
    steps=5,
):
    """Generic test for agent-based models to verify visual changes after steps.

    For more details, see the documentation:
        https://solara.dev/documentation/advanced/howto/testing#testing-widgets-using-solara-server
    """
    try:
        # Create visualizations for the initial model state
        space_viz = space_component(model, agent_portrayal)
        initial_graph = None

        if measure_config:
            graph_viz = PlotMatplotlib(model=model, measure=measure_config)

        # Display and capture the initial visualizations
        display(space_viz)
        initial_space = screenshot_newest_image(page_session)

        if measure_config:
            display(graph_viz)
            initial_graph = screenshot_newest_image(page_session)

        # Run the model for specified number of steps
        model.run_for(steps)

        # Create new visualizations for the updated model state
        space_viz = space_component(model, agent_portrayal)
        changed_graph = None

        if measure_config:
            graph_viz = PlotMatplotlib(model=model, measure=measure_config)

        # Display and capture the updated visualizations
        display(space_viz)
        changed_space = screenshot_newest_image(page_session)

        if measure_config:
            display(graph_viz)
            changed_graph = screenshot_newest_image(page_session)

        # Convert screenshots to base64 for comparison
        initial_space_encoding = base64.b64encode(initial_space).decode()
        changed_space_encoding = base64.b64encode(changed_space).decode()

        if measure_config and initial_graph is not None and changed_graph is not None:
            initial_graph_encoding = base64.b64encode(initial_graph).decode()
            changed_graph_encoding = base64.b64encode(changed_graph).decode()

        # Assert that visualizations changed after running steps
        assert initial_space_encoding != changed_space_encoding, (
            "The space visualization did not change after steps."
        )

        if measure_config and initial_graph is not None and changed_graph is not None:
            assert initial_graph_encoding != changed_graph_encoding, (
                "The graph visualization did not change after steps."
            )
    except MemoryError:
        pytest.skip("Skipping test due to memory shortage.")
    except Exception:
        raise


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_schelling_model(solara_test, page_session: playwright.sync_api.Page):
    """Test schelling model behavior and visualization."""
    model = Schelling(scenario=SchellingScenario(rng=42))

    def agent_portrayal(agent):
        return AgentPortrayalStyle(
            color="tab:orange" if agent.type == 0 else "tab:blue"
        )

    measure_config = {"happy": "tab:green"}

    run_model_test(
        model=model,
        agent_portrayal=agent_portrayal,
        measure_config=measure_config,
        solara_test=solara_test,
        page_session=page_session,
    )


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_wolf_sheep_model(solara_test, page_session: playwright.sync_api.Page):
    """Test wolf-sheep model behavior and visualization."""
    from mesa.examples.advanced.wolf_sheep.agents import (  # noqa: PLC0415
        GrassPatch,
        Sheep,
        Wolf,
    )

    model = WolfSheep(scenario=WolfSheepScenario(rng=42))

    def agent_portrayal(agent):
        if agent is None:
            return

        if isinstance(agent, Wolf):
            return AgentPortrayalStyle(
                size=25,
                color="tab:red",
                marker="o",
                zorder=2,
            )
        elif isinstance(agent, Sheep):
            return AgentPortrayalStyle(
                size=25,
                color="tab:cyan",
                marker="o",
                zorder=2,
            )
        elif isinstance(agent, GrassPatch):
            return AgentPortrayalStyle(
                size=75,
                color="tab:green" if agent.fully_grown else "tab:brown",
                marker="s",
            )

    measure_config = {
        "n_wolves": "tab:orange",
        "n_sheep": "tab:cyan",
        "n_grass": "tab:green",
    }

    run_model_test(
        model=model,
        agent_portrayal=agent_portrayal,
        measure_config=measure_config,
        solara_test=solara_test,
        page_session=page_session,
    )


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_boid_flockers_model(solara_test, page_session: playwright.sync_api.Page):
    """Test boid flockers model behavior and visualization."""
    model = BoidFlockers(scenario=BoidsScenario(rng=42))

    def agent_portrayal(agent):
        return AgentPortrayalStyle(color="tab:blue")

    run_model_test(
        model=model,
        agent_portrayal=agent_portrayal,
        measure_config=None,
        solara_test=solara_test,
        page_session=page_session,
    )


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_boltzmann_wealth_model(solara_test, page_session: playwright.sync_api.Page):
    """Test Boltzmann wealth model behavior and visualization."""
    model = BoltzmannWealth(scenario=BoltzmannScenario(rng=42))

    def agent_portrayal(agent):
        return AgentPortrayalStyle(color=agent.wealth)

    measure_config = "gini"

    run_model_test(
        model=model,
        agent_portrayal=agent_portrayal,
        measure_config=measure_config,
        solara_test=solara_test,
        page_session=page_session,
    )


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_virus_on_network_model(solara_test, page_session: playwright.sync_api.Page):
    """Test virus on network model behavior and visualization."""
    from mesa.examples.basic.virus_on_network.model import State  # noqa: PLC0415

    model = VirusOnNetwork(scenario=VirusScenario(rng=42))

    def agent_portrayal(agent):
        node_color_dict = {
            State.INFECTED: "tab:red",
            State.SUSCEPTIBLE: "tab:green",
            State.RESISTANT: "tab:gray",
        }
        return AgentPortrayalStyle(color=node_color_dict[agent.state], size=10)

    measure_config = {
        "infected": "tab:red",
        "susceptible": "tab:green",
        "resistant": "tab:gray",
    }

    run_model_test(
        model=model,
        agent_portrayal=agent_portrayal,
        measure_config=measure_config,
        solara_test=solara_test,
        page_session=page_session,
    )


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_conways_game_of_life_model(
    solara_test, page_session: playwright.sync_api.Page
):
    """Test Conway's Game of Life model behavior and visualization."""
    model = ConwaysGameOfLife(scenario=GameOfLifeScenario(rng=42))

    def agent_portrayal(agent):
        return AgentPortrayalStyle(
            color="white" if agent.state == 0 else "black",
            marker="s",
            size=25,
        )

    measure_config = None

    run_model_test(
        model=model,
        agent_portrayal=agent_portrayal,
        measure_config=measure_config,
        solara_test=solara_test,
        page_session=page_session,
    )


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_epstein_civil_violence_model(
    solara_test, page_session: playwright.sync_api.Page
):
    """Test Epstein civil violence model behavior and visualization."""
    from mesa.examples.advanced.epstein_civil_violence.agents import (  # noqa: PLC0415
        Citizen,
        CitizenState,
        Cop,
    )
    from mesa.examples.advanced.epstein_civil_violence.app import (  # noqa: PLC0415
        COP_COLOR,
        agent_colors,
    )

    model = EpsteinCivilViolence()

    def agent_portrayal(agent):
        if agent is None:
            return

        if isinstance(agent, Citizen):
            return AgentPortrayalStyle(
                size=50,
                color=agent_colors[agent.state],
            )
        elif isinstance(agent, Cop):
            return AgentPortrayalStyle(
                size=50,
                color=COP_COLOR,
            )

    measure_config = {state.name: agent_colors[state] for state in CitizenState}

    run_model_test(
        model=model,
        agent_portrayal=agent_portrayal,
        measure_config=measure_config,
        solara_test=solara_test,
        page_session=page_session,
    )


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_sugarscape_g1mt_model(solara_test, page_session: playwright.sync_api.Page):
    """Test Sugarscape G1mt model behavior and visualization."""
    from mesa.examples.advanced.sugarscape_g1mt.model import (  # noqa: PLC0415
        SugarScapeScenario,
    )

    model = SugarscapeG1mt(SugarScapeScenario(rng=42))

    def agent_portrayal(agent):
        return AgentPortrayalStyle(marker="o", color="red", size=10)

    measure_config = "price"

    run_model_test(
        model=model,
        agent_portrayal=agent_portrayal,
        measure_config=measure_config,
        solara_test=solara_test,
        page_session=page_session,
        steps=50,
    )


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_pd_grid_model(solara_test, page_session: playwright.sync_api.Page):
    """Test Prisoner's Dilemma model behavior and visualization."""
    model = PdGrid(scenario=PrisonersDilemmaScenario(rng=42))

    def agent_portrayal(agent):
        return AgentPortrayalStyle(
            color="blue" if agent.move == "C" else "red",
            marker="s",  # square marker
            size=25,
        )

    measure_config = "cooperating_agents"

    run_model_test(
        model=model,
        agent_portrayal=agent_portrayal,
        measure_config=measure_config,
        solara_test=solara_test,
        page_session=page_session,
    )


def test_wolf_sheep_app_picks_the_plot_for_its_measures():
    """The example only plots the grass if the model has it."""
    for grass in (False, True):
        model = WolfSheep(scenario=WolfSheepScenario(grass=grass, rng=42))
        assert lineplot_component.f(model) is not None


# fixme: model has no space, so test code breaks on this
# @pytest.mark.filterwarnings("ignore::DeprecationWarning")
# def test_alliance_model(solara_test, page_session: playwright.sync_api.Page):
#     """Test alliance formation visualization."""
#     model = MultiLevelAllianceModel(scenario=AllianceScenario(n=50, rng=42))
#
#     def agent_portrayal(agent):
#         return AgentPortrayalStyle()
#
#     run_model_test(
#         model=model,
#         agent_portrayal=agent_portrayal,
#         measure_config=None,
#         solara_test=solara_test,
#         page_session=page_session,
#     )


@pytest.mark.parametrize("value", [5, 5.0], ids=["int", "float"])
def test_long_slider_label_leaves_room_for_the_slider(
    solara_test, page_session: playwright.sync_api.Page, value
):
    """A long label wraps, instead of pushing the slider out of the sidebar."""
    short, long = "Short label", "Mean time between an agent's arrivals, in days"
    no_spaces = "probability_of_infection_per_contact"
    params = {
        "short": Slider(short, value, 0, 10),
        "long": Slider(long, value, 0, 10),
        "no_spaces": Slider(no_spaces, value, 0, 10),
    }

    # about the width of the Model Parameters card
    inputs = UserInputs(params, on_change=lambda name, value: None)
    display(solara.Column(children=[inputs], style={"width": "300px"}))

    def width(label):
        slider = page_session.locator(".v-input.v-slider", has_text=label)
        return slider.locator(".v-slider-track__background").bounding_box()["width"]

    # The style can reach the page after the sliders, so wait for it to take effect
    page_session.wait_for_function(
        """() => {
            const tracks = [...document.querySelectorAll(".v-slider-track__background")];
            return tracks.length === 3
                && tracks.every((track) => track.getBoundingClientRect().width > 50);
        }""",
        timeout=10_000,
    )
    assert width(short) > width(long)
    assert width(short) > width(no_spaces)
