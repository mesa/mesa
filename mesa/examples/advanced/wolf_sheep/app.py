import solara

from mesa.examples.advanced.wolf_sheep.agents import GrassPatch, Sheep, Wolf
from mesa.examples.advanced.wolf_sheep.model import WolfSheep, WolfSheepScenario
from mesa.visualization import (
    CommandConsole,
    Slider,
    SolaraViz,
    SpaceRenderer,
    make_plot_component,
)
from mesa.visualization.components import AgentPortrayalStyle
from mesa.visualization.solara_viz import create_space_component


def wolf_sheep_portrayal(agent):
    if agent is None:
        return

    portrayal = AgentPortrayalStyle(
        size=50,
        marker="o",
        zorder=2,
    )

    if isinstance(agent, Wolf):
        portrayal.update(("color", "red"))
    elif isinstance(agent, Sheep):
        portrayal.update(("color", "cyan"))
    elif isinstance(agent, GrassPatch):
        if agent.fully_grown:
            portrayal.update(("color", "tab:green"))
        else:
            portrayal.update(("color", "tab:brown"))
        portrayal.update(("marker", "s"), ("size", 125), ("zorder", 1))

    return portrayal


model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    "grass": {
        "type": "Select",
        "value": True,
        "values": [True, False],
        "label": "grass regrowth enabled?",
    },
    "grass_regrowth_time": Slider("Grass Regrowth Time", 30, 1, 50),
    "initial_sheep": Slider("Initial Sheep Population", 100, 10, 300),
    "sheep_reproduce": Slider("Sheep Reproduction Rate", 0.04, 0.01, 1.0, 0.01),
    "initial_wolves": Slider("Initial Wolf Population", 50, 5, 100),
    "wolf_reproduce": Slider(
        "Wolf Reproduction Rate",
        0.05,
        0.01,
        1.0,
        0.01,
    ),
    "wolf_gain_from_food": Slider("Wolf Gain From Food Rate", 20, 1, 50),
    "sheep_gain_from_food": Slider("Sheep Gain From Food", 4, 1, 10),
}


def post_process_space(ax):
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def post_process_lines(ax):
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.9))


lineplot_with_grass, _ = make_plot_component(
    {"Wolves": "tab:orange", "Sheep": "tab:cyan", "Grass": "tab:green"},
    post_process=post_process_lines,
)
lineplot_without_grass, _ = make_plot_component(
    {"Wolves": "tab:orange", "Sheep": "tab:cyan"},
    post_process=post_process_lines,
)


@solara.component
def lineplot_component(model):
    """Plot the measures this model collects.

    The collector only has a Grass column when grass is enabled, so asking the
    plot for it with grass off would fail.
    """
    plot = lineplot_with_grass if model.grass else lineplot_without_grass
    return plot(model)


model = WolfSheep(scenario=WolfSheepScenario(rng=42))
# The grid shows the grass, and on which patch each animal is
renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(wolf_sheep_portrayal)
renderer.render()
renderer.post_process = post_process_space

# The meadow shows where exactly the animals are
meadow_renderer = SpaceRenderer(model, backend="matplotlib", space="meadow")
meadow_renderer.setup_agents(wolf_sheep_portrayal)
meadow_renderer.render()
meadow_renderer.post_process = post_process_space

page = SolaraViz(
    model,
    renderer,
    components=[
        create_space_component(meadow_renderer),
        lineplot_component,
        CommandConsole,
    ],
    model_params=model_params,
    name="Wolf Sheep",
)
page  # noqa
