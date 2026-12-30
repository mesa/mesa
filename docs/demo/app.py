"""The page of the online demo, with a selection of Mesa's example models."""

import importlib

import solara

import mesa

# Title: (example, what to look for and try)
MODELS = {
    "Wolf-Sheep": (
        "advanced/wolf_sheep",
        "Wolves eat sheep and sheep eat grass, so their numbers rise and fall in turn. Lower *Wolf Gain From Food Rate* to 10 and press **Reset** to see if the wolves survive.",
    ),
    "Schelling": (
        "basic/schelling",
        "Everyone moves until enough neighbors are like them. Mild preferences already lead to segregation. Change *Homophily* and press **Reset** to see how much it takes.",
    ),
    "Civil Violence": (
        "advanced/epstein_civil_violence",
        "Citizens rebel when they feel wronged and see few cops, so calm periods end in sudden outbursts. Lower *Government Legitimacy* and press **Reset** for more unrest.",
    ),
    "Boids": (
        "basic/boid_flockers",
        "Each bird only follows its neighbors, but together they form flocks. Change *Vision of Bird* and press **Reset** to see larger or smaller groups.",
    ),
    "Virus": (
        "basic/virus_on_network",
        "A virus spreads over the connections of a network. Lower *Virus Spread Chance* and press **Reset** to see when an outbreak dies out.",
    ),
}


@solara.component
def Page():
    """Show one example at a time, starting with the first."""
    title = solara.use_reactive(next(iter(MODELS)))
    example, description = MODELS[title.value]

    solara.Title("Mesa demo")
    with solara.AppBarTitle():
        solara.Text("Mesa demo")
    solara.ToggleButtonsSingle(title, values=list(MODELS))
    solara.Markdown(
        f"Press **▶** in the sidebar. {description}\n\n"
        f"Mesa {mesa.__version__} · [About this model and its code](../examples/{example}.html)"
    )
    module = f"mesa.examples.{example.replace('/', '.')}.app"
    solara.Column(children=[importlib.import_module(module).page]).key(example)
