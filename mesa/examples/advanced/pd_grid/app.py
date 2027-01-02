"""
Solara-based visualization for the Spatial Prisoner's Dilemma Model.
"""

import altair as alt

from mesa.examples.advanced.pd_grid.model import PdGrid, PrisonersDilemmaScenario
from mesa.visualization import (
    Slider,
    SolaraViz,
    SpaceRenderer,
    make_plot_component,
)
from mesa.visualization.components import AgentPortrayalStyle


def pd_agent_portrayal(agent):
    """
    Portrayal function for rendering PD agents in the visualization.
    """
    return AgentPortrayalStyle(
        color="blue" if agent.move == "C" else "red", marker="s", size=25
    )


# The grid sliders go up to 100 x 100 agents, past Altair's default of 5000 rows
alt.data_transformers.disable_max_rows()

# Model parameters
model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    "width": Slider("Grid Width", value=50, min=10, max=100, step=1),
    "height": Slider("Grid Height", value=50, min=10, max=100, step=1),
    "activation_order": {
        "type": "Select",
        "value": "Simultaneous",
        "values": PdGrid.activation_regimes,
        "label": "Activation Regime",
    },
}


# Create plot for tracking cooperating agents over time
plot_component = make_plot_component("cooperation", backend="altair", grid=True)


def create_model(**params):
    return PdGrid(scenario=PrisonersDilemmaScenario(**params))


# Create grid and agent visualization component using Altair
def create_renderer(model):
    return (
        SpaceRenderer(model, backend="altair")
        .setup_agents(pd_agent_portrayal, "move")
        .render()
    )


# Create visualization with all components
page = SolaraViz(
    model=create_model,
    renderer=create_renderer,
    components=[plot_component],
    model_params=model_params,
    name="Spatial Prisoner's Dilemma",
)
page  # noqa B018
