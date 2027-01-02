from mesa.examples.advanced.sugarscape_g1mt.model import (
    SugarscapeG1mt,
    SugarScapeScenario,
)
from mesa.visualization import Slider, SolaraViz, SpaceRenderer, make_plot_component
from mesa.visualization.components import AgentPortrayalStyle, PropertyLayerStyle


def agent_portrayal(agent):
    return AgentPortrayalStyle(
        x=agent.cell.coordinate[0],
        y=agent.cell.coordinate[1],
        color="black",
        marker="o",
        size=10,
        zorder=1,
    )


def property_layer_portrayal(layer):
    if layer == "sugar":
        return PropertyLayerStyle(
            color="blue", alpha=0.8, colorbar=True, vmin=0, vmax=4
        )
    return PropertyLayerStyle(color="red", alpha=0.8, colorbar=True, vmin=0, vmax=4)


def post_process(chart):
    chart = chart.properties(width=400, height=400)
    return chart


model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    # Population parameters
    "initial_population": Slider(
        "Initial Population", value=200, min=50, max=500, step=10
    ),
    # Agent endowment parameters
    "endowment_min": Slider("Min Initial Endowment", value=25, min=5, max=30, step=1),
    "endowment_max": Slider("Max Initial Endowment", value=50, min=30, max=100, step=1),
    # Metabolism parameters
    "metabolism_min": Slider("Min Metabolism", value=1, min=1, max=3, step=1),
    "metabolism_max": Slider("Max Metabolism", value=5, min=3, max=8, step=1),
    # Vision parameters
    "vision_min": Slider("Min Vision", value=1, min=1, max=3, step=1),
    "vision_max": Slider("Max Vision", value=5, min=3, max=8, step=1),
    # Trade parameter
    "enable_trade": {"type": "Checkbox", "value": True, "label": "Enable Trading"},
}


def create_model(**params):
    return SugarscapeG1mt(scenario=SugarScapeScenario(**params))


# Here, the renderer uses the Altair backend, while the plot components
# use the Matplotlib backend.
# Both can be mixed and matched to enhance the visuals of your model.
def create_renderer(model):
    renderer = (
        SpaceRenderer(model, backend="altair")
        .setup_agents(agent_portrayal)
        .setup_property_layer(property_layer_portrayal)
    )
    renderer.render()
    renderer.post_process = post_process
    return renderer


# Note: It is advised to switch the pages after pausing the model
# on the Solara dashboard.
page = SolaraViz(
    create_model,
    create_renderer,
    components=[
        make_plot_component("market", "price_spread"),
        make_plot_component("market", "n_traders", page=1),
        make_plot_component("market", "price", page=1),
    ],
    model_params=model_params,
    name="Sugarscape {G1, M, T}",
    play_interval=150,
)
page  # noqa
