import altair as alt
import pandas as pd
import solara

from mesa.examples.advanced.alliance_formation.model import (
    AllianceScenario,
    MultiLevelAllianceModel,
)
from mesa.visualization import SolaraViz
from mesa.visualization.utils import update_counter

model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    "n": {
        "type": "SliderInt",
        "value": 50,
        "label": "Number of agents:",
        "min": 10,
        "max": 100,
        "step": 1,
    },
    "std_dev": {
        "type": "SliderFloat",
        "value": 0.1,
        "label": "Attribute variation:",
        "min": 0.01,
        "max": 0.4,
        "step": 0.01,
    },
}

# Create visualization elements. The visualization elements are solara components
# that receive the model instance as a "prop" and display it in a certain way.
# Under the hood these are just classes that receive the model instance.
# You can also author your own visualization elements, which can also be functions
# that receive the model instance and return a valid solara component.


@solara.component
def plot_network(model):
    update_counter.get()

    # Draw each level in rows of at most 15 agents, with the lowest level at the bottom
    agents_per_row = 15
    nodes = []
    y = 0
    for level, agents in sorted(model.agents.groupby("level")):
        for i, agent in enumerate(agents):
            row, column = divmod(i, agents_per_row)
            row_length = min(agents_per_row, len(agents) - row * agents_per_row)
            nodes.append(
                {
                    "id": agent.unique_id,
                    "x": column - (row_length - 1) / 2,
                    "y": y + row,
                    "level": level,
                    "power": round(agent.power, 3),
                    "position": round(agent.position, 3),
                }
            )
        y = nodes[-1]["y"] + 2

    nodes = pd.DataFrame(nodes)
    locations = nodes.set_index("id")[["x", "y"]]
    edges = pd.DataFrame(
        [
            [*locations.loc[source], *locations.loc[target]]
            for source, target in model.network.edges
        ],
        columns=["x", "y", "x2", "y2"],
    )

    x = alt.X("x:Q", axis=None, scale=alt.Scale(padding=20))
    y = alt.Y("y:Q", axis=None, scale=alt.Scale(padding=20))
    edges_chart = (
        alt.Chart(edges)
        .mark_rule(color="gray", opacity=0.5)
        .encode(x=x, y=y, x2="x2:Q", y2="y2:Q")
    )
    nodes_chart = (
        alt.Chart(nodes)
        .mark_circle(opacity=1)
        .encode(
            x=x,
            y=y,
            # A categorical scheme, so a level keeps its color during the run
            color=alt.Color("level:N", scale=alt.Scale(scheme="set2"), title="Level"),
            # A fixed domain, so a level also keeps its size. Levels go up to 6
            size=alt.Size(
                "level:Q",
                scale=alt.Scale(domain=[0, 6], range=[250, 600]),
                legend=None,
            ),
            tooltip=["id:N", "level:N", "power:Q", "position:Q"],
        )
    )
    labels_chart = alt.Chart(nodes).mark_text(fontSize=10).encode(x=x, y=y, text="id:N")

    chart = (
        alt.layer(edges_chart, nodes_chart, labels_chart)
        .properties(width=460, height=360)
        .configure_view(strokeWidth=0)
        .interactive()
    )
    solara.FigureAltair(chart)


def create_model(**params):
    return MultiLevelAllianceModel(scenario=AllianceScenario(**params))


# Create the SolaraViz page. This will automatically create a server and display the
# visualization elements in a web browser.
# Display it using the following command in the example directory:
# solara run app.py
# It will automatically update and display any changes made to this file
page = SolaraViz(
    create_model,
    components=[plot_network],
    model_params=model_params,
    name="Alliance Formation Model",
)
page  # noqa
