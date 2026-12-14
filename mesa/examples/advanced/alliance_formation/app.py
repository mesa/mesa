import math
from collections import defaultdict

import altair as alt
import pandas as pd

# import matplotlib.pyplot as plt
# import networkx as nx
import solara

# from matplotlib.figure import Figure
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
    g = model.network

    # Group nodes by hierarchy level in deterministic order and wrap dense levels
    # into sub rows so large populations spread across 2D space instead of crowding
    nodes_by_level = defaultdict(list)

    for node in sorted(g.nodes):
        nodes_by_level[g.nodes[node]["level"]].append(node)

    max_per_row = 15
    pos = {}
    y_cursor = 0.0
    for level in sorted(nodes_by_level):
        level_nodes = nodes_by_level[level]
        n_rows = math.ceil(len(level_nodes) / max_per_row)
        for idx, node in enumerate(level_nodes):
            row_in_level = idx // max_per_row
            col_in_row = idx % max_per_row
            items_in_row = min(
                max_per_row, len(level_nodes) - row_in_level * max_per_row
            )
            x = col_in_row - (items_in_row - 1) / 2
            y = y_cursor + row_in_level * 0.7
            pos[node] = (x, y)
        y_cursor += (n_rows - 1) * 0.7 + 1.4

    agents_by_id = {agent.unique_id: agent for agent in model.agents}
    node_rows = []
    for node in sorted(g.nodes):
        agent = agents_by_id.get(node)
        level = g.nodes[node]["level"]
        node_rows.append(
            {
                "id": str(node),
                "x": pos[node][0],
                "y": pos[node][1],
                "level": level,
                "size": g.nodes[node]["size"],
                "power": round(agent.power, 3) if agent else None,
                "position": round(agent.position, 3) if agent else None,
                "show_label": len(nodes_by_level[level]) <= 20,
            }
        )
    nodes_df = pd.DataFrame(node_rows)

    x_enc = alt.X("x:Q", axis=None, scale=alt.Scale(padding=20))
    y_enc = alt.Y("y:Q", axis=None, scale=alt.Scale(padding=20))

    nodes_chart = (
        alt.Chart(nodes_df)
        .mark_circle(opacity=0.9, stroke="white", strokeWidth=1)
        .encode(
            x=x_enc,
            y=y_enc,
            color=alt.Color(
                "level:O",
                scale=alt.Scale(scheme="redblue", reverse=True),
                legend=alt.Legend(title="Level"),
            ),
            size=alt.Size("size:Q", scale=alt.Scale(range=[120, 600]), legend=None),
            tooltip=["id:N", "level:O", "power:Q", "position:Q"],
        )
    )

    labels_chart = (
        alt.Chart(nodes_df[nodes_df["show_label"]])
        .mark_text(fontSize=10, fontWeight="bold", color="black")
        .encode(x=x_enc, y=y_enc, text="id:N")
    )

    edge_rows = [
        {
            "x": pos[u][0],
            "y": pos[u][1],
            "x2": pos[v][0],
            "y2": pos[v][1],
        }
        for u, v in g.edges
    ]

    layers = []
    if edge_rows:
        edges_df = pd.DataFrame(edge_rows)
        edges_chart = (
            alt.Chart(edges_df)
            .mark_rule(color="#888888", opacity=0.45, strokeWidth=1)
            .encode(x=x_enc, y=y_enc, x2="x2:Q", y2="y2:Q")
        )
        layers.append(edges_chart)

    layers.extend([nodes_chart, labels_chart])
    chart = (
        alt.layer(*layers)
        .properties(width=460, height=360)
        .interactive()
        .configure_view(strokeWidth=0)
    )

    solara.FigureAltair(chart)


model = MultiLevelAllianceModel(scenario=AllianceScenario(n=50, rng=42))


page = SolaraViz(
    model,
    components=[plot_network],
    model_params=model_params,
    name="Alliance Formation Model",
)
page  # noqa
