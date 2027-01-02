from mesa.examples.basic.boltzmann_wealth_model.model import (
    BoltzmannScenario,
    BoltzmannWealth,
)
from mesa.mesa_logging import INFO, log_to_stderr
from mesa.visualization import (
    SolaraViz,
    SpaceRenderer,
    make_plot_component,
)
from mesa.visualization.components import AgentPortrayalStyle

log_to_stderr(INFO)


def agent_portrayal(agent):
    return AgentPortrayalStyle(
        color=agent.wealth,
        tooltip={"Agent ID": agent.unique_id, "Wealth": agent.wealth},
    )  # we are using a colormap to translate wealth to color


model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    "n": {
        "type": "SliderInt",
        "value": 100,
        "label": "Number of agents:",
        "min": 10,
        "max": 200,
        "step": 1,
    },
    "width": 10,
    "height": 10,
}


def create_model(**params):
    return BoltzmannWealth(scenario=BoltzmannScenario(**params))


# The SpaceRenderer is responsible for drawing the model's space and agents.
# It builds the visualization in layers, first drawing the grid structure,
# and then drawing the agents on top. It uses a specified backend
# (like "altair" or "matplotlib") for creating the plots.
def create_renderer(model):
    return (
        SpaceRenderer(model, backend="altair")
        .setup_structure(  # To customize the grid appearance.
            color="black", linestyle="--", alpha=0.3
        )
        .setup_agents(  # Color by wealth, with a colorbar to read it from.
            agent_portrayal,
            ["unique_id", "wealth"],
            cmap="viridis",
            vmin=0,
            vmax=10,
            colorbar=True,
            colorbar_label="Wealth",
        )
        .render()
    )


# Creates a line plot of the model's gini attribute.
GiniPlot = make_plot_component("inequality")

# The SolaraViz page combines the model, renderer, and components into a web interface.
# To run the visualization, save this code as app.py and run `solara run app.py`
page = SolaraViz(
    create_model,
    create_renderer,
    components=[GiniPlot],
    model_params=model_params,
    name="Boltzmann Wealth Model",
)
page  # noqa
