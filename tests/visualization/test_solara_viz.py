"""Test Solara visualizations - Modern API."""

import random
import re
import threading
import time
import unittest
from unittest.mock import Mock

import altair as alt
import ipyvue
import ipyvuetify as vw
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import solara
from solara.widgets import VegaLite

import mesa
from mesa.discrete_space import CellAgent, OrthogonalMooreGrid
from mesa.experimental.scenarios import Scenario
from mesa.visualization import command_console, make_plot_component
from mesa.visualization.backends.altair_backend import AltairBackend
from mesa.visualization.backends.matplotlib_backend import MatplotlibBackend
from mesa.visualization.command_console import (
    CommandConsole,
    ConsoleEntry,
    ConsoleManager,
    format_command_html,
    format_output_html,
)
from mesa.visualization.components import AgentPortrayalStyle, PropertyLayerStyle
from mesa.visualization.components.altair_components import PlotAltair
from mesa.visualization.components.matplotlib_components import PlotMatplotlib
from mesa.visualization.solara_viz import (
    ComponentsView,
    ModelController,
    ModelCreator,
    Slider,
    SolaraViz,
    SpaceRendererComponent,
    UserInputs,
    _check_model_params,
    _fit_plot_size,
    _validate_model_params,
    copy_renderer,
)
from mesa.visualization.space_renderer import SpaceRenderer
from mesa.visualization.utils import force_update, update_counter


class TestMakeUserInput(unittest.TestCase):  # noqa: D101
    def test_unsupported_type(self):  # noqa: D102
        @solara.component
        def Test(user_params):
            UserInputs(user_params)

        """unsupported input type should raise ValueError"""
        # bogus type
        with self.assertRaisesRegex(ValueError, "not a supported input type"):
            solara.render(Test({"mock": {"type": "bogus"}}), handle_error=False)

        # no type is specified
        with self.assertRaisesRegex(ValueError, "not a supported input type"):
            solara.render(Test({"mock": {}}), handle_error=False)

    def test_input_text_field(self):
        """Test that 'InputText' type correctly creates a vw.TextField."""

        @solara.component
        def Test(user_params):
            UserInputs(user_params)

        options = {"type": "InputText", "value": "JohnDoe", "label": "Agent Name"}
        _, rc = solara.render(Test({"agent_name": options}), handle_error=False)
        textfield = rc.find(vw.TextField).widget
        assert textfield.v_model == "JohnDoe"
        assert textfield.label == "Agent Name"

    def test_slider_int(self):  # noqa: D102
        @solara.component
        def Test(user_params):
            UserInputs(user_params)

        options = {
            "type": "SliderInt",
            "value": 10,
            "label": "number of agents",
            "min": 10,
            "max": 20,
            "step": 1,
        }
        user_params = {"num_agents": options}
        _, rc = solara.render(Test(user_params), handle_error=False)
        slider_int = rc.find(vw.Slider).widget

        assert slider_int.v_model == options["value"]
        assert slider_int.label == options["label"]
        assert slider_int.min == options["min"]
        assert slider_int.max == options["max"]
        assert slider_int.step == options["step"]

    def test_checkbox(self):  # noqa: D102
        @solara.component
        def Test(user_params):
            UserInputs(user_params)

        options = {"type": "Checkbox", "value": True, "label": "On"}
        user_params = {"num_agents": options}
        _, rc = solara.render(Test(user_params), handle_error=False)
        checkbox = rc.find(vw.Checkbox).widget

        assert checkbox.v_model == options["value"]
        assert checkbox.label == options["label"]

    def test_label_fallback(self):
        """Name should be used as fallback label."""

        @solara.component
        def Test(user_params):
            UserInputs(user_params)

        options = {"type": "SliderInt", "value": 10}
        user_params = {"num_agents": options}
        _, rc = solara.render(Test(user_params), handle_error=False)
        slider_int = rc.find(vw.Slider).widget

        assert slider_int.v_model == options["value"]
        assert slider_int.label == "num_agents"
        assert slider_int.min is None
        assert slider_int.max is None
        assert slider_int.step is None


@pytest.mark.parametrize(
    ("reporter", "measure"),
    [
        ("Volume", "Balance"),
        ("index", "Balance"),
        ("Value", "Balance"),
        ("index", "index"),
        ("Step", "Step"),
        ("Value", "Value"),
        ("Measure", "Measure"),
        ("Step", {"Step": "red", "Balance": "blue"}),
    ],
)
def test_altair_plot_reporter_names(reporter, measure, mocker):
    """Reporter names must preserve the step index and the values of each series."""
    model = mesa.Model(rng=1)
    model.datacollector = mesa.DataCollector(
        model_reporters={"Balance": "balance", reporter: "indicator"}
    )
    values = {"Balance": [37, 51], reporter: [108, 103]}
    for model.balance, model.indicator in zip(values["Balance"], values[reporter]):
        model.datacollector.collect(model)

    post_process = mocker.Mock(side_effect=lambda chart: chart)
    plot, _ = make_plot_component(measure, backend="altair", post_process=post_process)
    _, context = solara.render(plot(model), handle_error=False)
    context.close()

    chart = post_process.call_args.args[0]
    names = [measure] if isinstance(measure, str) else list(measure)
    assert list(chart.data.itertuples(index=False, name=None)) == [
        (step, name, value) for name in names for step, value in enumerate(values[name])
    ]
    encoding = chart.to_dict()["encoding"]
    assert encoding["x"]["field"] == "Step"
    assert encoding["y"]["field"] == "Value"
    assert [tip["field"] for tip in encoding["tooltip"]] == ["Step", "Measure", "Value"]
    if isinstance(measure, dict):
        assert encoding["color"]["field"] == "Measure"
        assert encoding["color"]["scale"] == {
            "domain": list(measure),
            "range": ["#ff0000ff", "#0000ffff"],
        }


def test_altair_plot_preserves_named_index(mocker):
    """Use the collector index as Step without altering the source frame."""
    frame = pd.DataFrame({"Balance": [37, 51]}, index=pd.Index([26, 7], name="tick"))
    original = frame.copy(deep=True)
    model = mesa.Model(rng=1)
    model.datacollector = mocker.Mock(spec=mesa.DataCollector)
    model.datacollector.get_model_vars_dataframe.return_value = frame

    post_process = mocker.Mock(side_effect=lambda chart: chart)
    plot, _ = make_plot_component(
        "Balance", backend="altair", post_process=post_process
    )
    _, context = solara.render(plot(model), handle_error=False)
    context.close()

    chart = post_process.call_args.args[0]
    assert chart.data["Step"].tolist() == [26, 7]
    assert chart.data["Value"].tolist() == [37, 51]
    pd.testing.assert_frame_equal(frame, original)


def test_altair_plot_labels_steps_as_whole_numbers(mocker):
    """The Step axis asks for whole-number labels in a way Vega-Lite 5 keeps."""
    model = mesa.Model(rng=1)
    model.datacollector = mocker.Mock(spec=mesa.DataCollector)
    model.datacollector.get_model_vars_dataframe.return_value = pd.DataFrame(
        {"Balance": [37, 51]}
    )

    post_process = mocker.Mock(side_effect=lambda chart: chart)
    plot, _ = make_plot_component(
        "Balance", backend="altair", post_process=post_process
    )
    _, context = solara.render(plot(model), handle_error=False)
    context.close()

    axis = post_process.call_args.args[0].to_dict()["encoding"]["x"]["axis"]
    assert axis["tickMinStep"] == 1
    assert axis["format"] == "d"
    assert axis["labelExpr"] == "datum.value % 1 === 0 ? datum.label : ''"


@pytest.mark.parametrize(
    ("color", "expected"),
    [("tab:orange", "#ff7f0eff"), ((1, 0, 0, 0.5), "#ff000080")],
)
def test_altair_plot_converts_matplotlib_colors(color, expected, mocker):
    """Matplotlib colors reach Vega as hex, with their alpha kept."""
    model = mesa.Model(rng=1)
    model.datacollector = mesa.DataCollector(model_reporters={"Balance": "balance"})
    model.balance = 37
    model.datacollector.collect(model)

    post_process = mocker.Mock(side_effect=lambda chart: chart)
    plot, _ = make_plot_component(
        {"Balance": color}, backend="altair", post_process=post_process
    )
    _, context = solara.render(plot(model), handle_error=False)
    context.close()

    chart = post_process.call_args.args[0]
    assert chart.to_dict()["encoding"]["color"]["scale"]["range"] == [expected]


@pytest.mark.parametrize(
    ("measure", "title"),
    [("Balance", "Balance"), (["Debt", "Balance"], None), ({"Debt": "red"}, None)],
)
def test_altair_plot_titles_y_axis_like_matplotlib(measure, title, mocker):
    """As in Matplotlib, only a single measure titles the y-axis."""
    model = mesa.Model(rng=1)
    model.datacollector = mesa.DataCollector(
        model_reporters={"Balance": "balance", "Debt": "debt"}
    )
    model.balance, model.debt = 37, 5
    model.datacollector.collect(model)

    post_process = mocker.Mock(side_effect=lambda chart: chart)
    plot, _ = make_plot_component(measure, backend="altair", post_process=post_process)
    _, context = solara.render(plot(model), handle_error=False)
    context.close()

    axis = post_process.call_args.args[0].to_dict()["encoding"]["y"]["axis"]
    assert axis["title"] == title


@pytest.mark.parametrize(
    ("measure", "colors"),
    [
        ("Balance", ["#1f77b4ff"]),
        (["Debt", "Balance", "Income"], ["#1f77b4ff", "#ff7f0eff", "#2ca02cff"]),
    ],
)
def test_altair_plot_uses_matplotlib_color_cycle(measure, colors, mocker):
    """Measures get Matplotlib's colors in the order given, and one measure no legend."""
    model = mesa.Model(rng=1)
    model.datacollector = mesa.DataCollector(
        model_reporters={"Balance": "balance", "Debt": "debt", "Income": "income"}
    )
    model.balance, model.debt, model.income = 37, 5, 12
    model.datacollector.collect(model)

    post_process = mocker.Mock(side_effect=lambda chart: chart)
    plot, _ = make_plot_component(measure, backend="altair", post_process=post_process)
    _, context = solara.render(plot(model), handle_error=False)
    context.close()

    color = post_process.call_args.args[0].to_dict()["encoding"]["color"]
    names = [measure] if isinstance(measure, str) else measure
    assert color["scale"] == {"domain": names, "range": colors}
    assert ("legend" in color and color["legend"] is None) == isinstance(measure, str)


@pytest.mark.parametrize(
    ("measure", "count"), [("Balance", 1), (["Balance", "Debt"], 2)]
)
def test_altair_plot_without_cycle_colors(measure, count, mocker, monkeypatch):
    """Use Matplotlib's line color when the cycle only sets linestyles."""
    model = mesa.Model(rng=1)
    model.datacollector = mesa.DataCollector(
        model_reporters={"Balance": "balance", "Debt": "debt"}
    )
    model.balance, model.debt = 37, 5
    model.datacollector.collect(model)

    post_process = mocker.Mock(side_effect=lambda chart: chart)
    plot, _ = make_plot_component(measure, backend="altair", post_process=post_process)
    monkeypatch.setattr(
        "mesa.visualization.components.altair_components.rcParams",
        {
            "axes.prop_cycle": plt.cycler(linestyle=["-", "--"]),
            "lines.color": "black",
        },
    )
    _, context = solara.render(plot(model), handle_error=False)
    context.close()

    color = post_process.call_args.args[0].to_dict()["encoding"]["color"]
    assert color["scale"]["range"] == ["#000000ff"] * count


@pytest.mark.parametrize("plot_component", [PlotMatplotlib, PlotAltair])
def test_plot_component_rejects_none_dict_color(plot_component):
    """Dict measures with a None color raise ValueError in both backends."""
    model = mesa.Model(rng=1)
    model.datacollector = mesa.DataCollector(
        model_reporters={"Balance": "balance", "Debt": "debt"}
    )
    model.balance, model.debt = 37, 5
    model.datacollector.collect(model)

    with pytest.raises(ValueError, match="Color for measure 'Balance' cannot be None"):
        plot_component.f(model, {"Debt": "red", "Balance": None})


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_solara_viz_backends(mocker, backend):
    """Validates BOTH backends using the modern API."""
    spy_structure = mocker.spy(SpaceRenderer, "draw_structure")
    spy_agents = mocker.spy(SpaceRenderer, "draw_agents")
    spy_properties = mocker.spy(SpaceRenderer, "draw_property_layer")

    class MockModel(mesa.Model):
        def __init__(self):
            super().__init__()
            self.grid = OrthogonalMooreGrid(
                (10, 10), torus=True, random=random.Random(42)
            )
            self.grid.create_property_layer("sugar", default_value=10.0, dtype=float)

            agent = CellAgent(self)
            agent.cell = self.grid[
                (
                    5,
                    5,
                )
            ]

    model = MockModel()

    def agent_portrayal(_):
        return AgentPortrayalStyle(marker="o", color="gray")

    def property_layer_portrayal(_):
        return PropertyLayerStyle(colormap="viridis")

    renderer = (
        SpaceRenderer(model, backend=backend)
        .setup_agents(agent_portrayal)
        .setup_property_layer(property_layer_portrayal)
        .render()
    )

    solara.render(SolaraViz(model, renderer, components=[]))

    assert renderer.backend == backend

    if backend == "matplotlib":
        assert isinstance(renderer.backend_renderer, MatplotlibBackend)
    elif backend == "altair":
        assert isinstance(renderer.backend_renderer, AltairBackend)

    spy_structure.assert_called_with(renderer)
    spy_agents.assert_called_with(renderer)
    spy_properties.assert_called_with(renderer)

    # Test that nothing is drawn if the renderer is not passed
    spy_structure.reset_mock()
    spy_agents.reset_mock()
    spy_properties.reset_mock()
    solara.render(SolaraViz(model))
    assert spy_structure.call_count == 0
    assert spy_agents.call_count == 0
    assert spy_properties.call_count == 0


def test_solara_viz_default_components(mocker):
    """components="default" draws the space with an Altair SpaceRenderer."""
    spy_structure = mocker.spy(SpaceRenderer, "draw_structure")
    spy_agents = mocker.spy(SpaceRenderer, "draw_agents")

    model = mesa.Model(rng=42)
    model.grid = OrthogonalMooreGrid((5, 5), random=model.random)
    CellAgent(model).cell = model.grid[(2, 2)]

    solara.render(SolaraViz(model, components="default"), handle_error=False)

    renderer = spy_structure.call_args.args[0]
    assert renderer.backend == "altair"
    assert renderer.space is model.grid
    spy_agents.assert_called_with(renderer)

    # An explicit renderer replaces the default one
    explicit = SpaceRenderer(model, backend="matplotlib").render()
    spy_structure.reset_mock()
    solara.render(SolaraViz(model, explicit, components="default"), handle_error=False)
    assert {call.args[0] for call in spy_structure.call_args_list} == {explicit}


def test_slider():
    """Test the Slider component."""
    slider_float = Slider("Agent density", 0.8, 0.1, 1.0, 0.1)
    assert slider_float.is_float_slider
    assert slider_float.value == 0.8
    assert slider_float.get("value") == 0.8
    assert slider_float.min == 0.1
    assert slider_float.max == 1.0
    assert slider_float.step == 0.1
    slider_int = Slider("Homophily", 3, 0, 8, 1)
    assert not slider_int.is_float_slider
    slider_dtype_float = Slider("Homophily", 3, 0, 8, 1, dtype=float)
    assert slider_dtype_float.is_float_slider


@pytest.mark.parametrize(
    ("args", "kwargs", "expected"),
    [
        ((0.5, 0.0, 1.0), {}, 0.01),
        ((50.0, 0.0, 200.0), {}, 2.0),
        ((0.02, 0.0, 0.05), {}, 0.0005),
        ((0.5, 0.2, 0.9), {}, 0.007),
        ((np.float32(0.5), 0, 1), {}, 0.01),
        ((5, 0, 10), {"dtype": float}, 0.1),
        ((5, 0, 10), {}, 1),
        ((0.5, 0, 1), {"dtype": int}, 1),
        ((0.5, 0.0, 1.0, 0.25), {}, 0.25),
        ((0.0, 0.0, 10.0, 1), {}, 1),
    ],
)
def test_slider_default_step(args, kwargs, expected):
    """An omitted step depends on the slider type, a given one is kept."""
    slider = Slider("x", *args, **kwargs)
    assert slider.step == expected


def test_slider_numpy_float_types():
    """Test that NumPy floating-point scalars are detected as float sliders."""
    for dtype in (np.float16, np.float32, np.float64):
        slider = Slider(
            "Rate",
            dtype(0.5),
            dtype(0),
            dtype(1),
            dtype(0.25),
        )
        assert slider.is_float_slider, dtype.__name__


def test_slider_numpy_integer_types():
    """Test that NumPy integer scalars are detected as integer sliders."""
    slider = Slider("Number", np.int64(5), np.int64(1), np.int64(10), np.int64(1))
    assert not slider.is_float_slider
    assert type(slider.value) is int


def test_model_param_checks():
    """Test the model parameter checks."""

    class ModelWithOptionalParams:
        def __init__(self, required_param, optional_param=10):
            pass

    class ModelWithOnlyRequired:
        def __init__(self, param1, param2):
            pass

    class ModelWithKwargs:
        def __init__(self, **kwargs):
            pass

    # Test that optional params can be omitted
    _check_model_params(ModelWithOptionalParams.__init__, {"required_param": 1})

    # Test that optional params can be provided
    _check_model_params(
        ModelWithOptionalParams.__init__, {"required_param": 1, "optional_param": 5}
    )

    # Test that model_params are accepted if model uses **kwargs
    _check_model_params(ModelWithKwargs.__init__, {"another_kwarg": 6})

    # test hat kwargs are accepted even if no model_params are specified
    _check_model_params(ModelWithKwargs.__init__, {})

    # Test invalid parameter name raises ValueError
    with pytest.raises(
        ValueError, match=re.escape("Invalid model parameter: invalid_param")
    ):
        _check_model_params(
            ModelWithOptionalParams.__init__, {"required_param": 1, "invalid_param": 2}
        )

    # Test missing required parameter raises ValueError
    with pytest.raises(
        ValueError, match=re.escape("Missing required model parameter: param2")
    ):
        _check_model_params(ModelWithOnlyRequired.__init__, {"param1": 1})

    # Test passing extra parameters raises ValueError
    with pytest.raises(ValueError, match=re.escape("Invalid model parameter: extra")):
        _check_model_params(
            ModelWithOnlyRequired.__init__, {"param1": 1, "param2": 2, "extra": 3}
        )

    # Test empty params dict raises ValueError if required params
    with pytest.raises(ValueError, match=re.escape("Missing required model parameter")):
        _check_model_params(ModelWithOnlyRequired.__init__, {})

    # Test positional-only parameters raise ValueError (function and model instance)
    class ModelWithPositionalOnly:
        def __init__(self, param1, /, param2=10):
            pass

    with pytest.raises(
        ValueError,
        match=re.escape("Mesa's visualization requires the use of keyword arguments"),
    ):
        _check_model_params(
            ModelWithPositionalOnly.__init__, {"param1": 1, "param2": 10}
        )

    with pytest.raises(
        ValueError,
        match=re.escape("Mesa's visualization requires the use of keyword arguments"),
    ):
        _check_model_params(ModelWithPositionalOnly(1), {"param1": 1, "param2": 10})

    # Test var-positional (*args) parameters raise ValueError (function and model instance)
    class ModelWithVarPositional:
        def __init__(self, *args, param1=1):
            pass

    with pytest.raises(
        ValueError,
        match=re.escape("Mesa's visualization requires the use of keyword arguments"),
    ):
        _check_model_params(ModelWithVarPositional.__init__, {"param1": 1})

    with pytest.raises(
        ValueError,
        match=re.escape("Mesa's visualization requires the use of keyword arguments"),
    ):
        _check_model_params(ModelWithVarPositional(), {"param1": 1})


def test_model_creator():  # noqa: D103
    class ModelWithRequiredParam:
        def __init__(self, param1):
            pass

    solara.render(
        ModelCreator(
            solara.reactive(ModelWithRequiredParam(param1="mock")),
            user_params={"param1": 1},
        ),
        handle_error=False,
    )

    solara.render(
        ModelCreator(
            solara.reactive(ModelWithRequiredParam(param1="mock")),
            user_params={"param1": Slider("Param1", 10, 10, 100, 1)},
        ),
        handle_error=False,
    )

    with pytest.raises(ValueError, match=re.escape("Missing required model parameter")):
        solara.render(
            ModelCreator(
                solara.reactive(ModelWithRequiredParam(param1="mock")), user_params={}
            ),
            handle_error=False,
        )


# test that _check_model_params raises ValueError when *args are present
def test_check_model_params_with_args_only():
    """Test that _check_model_params raises ValueError when *args are present."""

    class ModelWithArgsOnly:
        def __init__(self, param1, *args):
            pass

    model_params = {"param1": 1}

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Mesa's visualization requires the use of keyword arguments to ensure the parameters are passed to Solara correctly. Please ensure all model parameters are of form param=value"
        ),
    ):
        _check_model_params(ModelWithArgsOnly.__init__, model_params)


def test_model_creator_with_scenario():
    """Test ModelCreator component with scenario parameters."""

    class TestScenario(Scenario):
        param1: float = 0.5
        param2: int = 10

    class TestModel(mesa.Model):
        def __init__(self, model_param=5, scenario: TestScenario | None = None):
            super().__init__(scenario=scenario)
            self.model_param = model_param

    scenario = TestScenario(param1=0.8, param2=15)
    model = TestModel(model_param=10, scenario=scenario)

    # Only include model parameters in user_params for ModelCreator
    # Scenario parameters are handled internally by the parameter splitting logic
    user_params = {
        "model_param": 20,
    }

    # Should render without error
    solara.render(
        ModelCreator(
            solara.reactive(model),
            user_params=user_params,
        ),
        handle_error=False,
    )


def test_raw_solara_component_in_model_params():  # noqa: D103
    with pytest.raises(
        TypeError,
        match="model_params\\['raw_param'\\] has unsupported type",
    ):
        _validate_model_params({"raw_param": solara.SliderInt("Raw", 10)})


class _CityMap:
    """Stands in for a fixed object a model is built from, like a graph or a map."""


class ModelWithFixedParam(mesa.Model):
    """Model that keeps the fixed parameter it was created with."""

    def __init__(self, n=10, fixed=None):  # noqa: D107
        super().__init__(rng=42)
        self.n = n
        self.fixed = fixed


@pytest.mark.parametrize(
    "fixed",
    [(20, 20), [1, 2, 3], None, _CityMap()],
    ids=["tuple", "list", "None", "object"],
)
def test_fixed_model_params_of_any_type_reach_the_model(fixed):
    """Fixed model_params are passed to the model as they are, whatever their type."""
    original = ModelWithFixedParam()
    model = solara.reactive(original)
    model_params = {"n": Slider("N", 10, 1, 50, 1), "fixed": fixed}

    @solara.component
    def Page():
        # The controls are in the sidebar, which needs an AppLayout
        with solara.AppLayout():
            SolaraViz(model, components=[], model_params=model_params)

    _, rc = solara.render(Page(), handle_error=False)
    rc.find(vw.Btn, children=["Reset"]).widget.click()

    assert model.value is not original  # Reset built a new model
    assert model.value.fixed is fixed


def test_valid_model_params_types_accepted():  # noqa: D103
    _validate_model_params(
        {
            "int_param": 5,
            "float_param": 0.5,
            "bool_param": False,
            "str_param": "hello",
        }
    )

    _validate_model_params({"slider_param": Slider("Slider", 5, 1, 10, 1)})

    _validate_model_params({"dict_param": {"type": "SliderInt", "value": 5}})


# ---------------------------------------------------------------------------
# Class-vs-instance validation tests
# ---------------------------------------------------------------------------


class DummyModel(mesa.Model):
    """A dummy model for validating SolaraViz class vs instance checks."""

    def __init__(self):
        """Initialize the dummy model."""
        super().__init__()


def test_solara_viz_rejects_class_instead_of_instance():
    """Verify TypeError properly raised when passing a Model class."""
    with pytest.raises(TypeError, match="initialized model instance") as exc_info:
        solara.render(
            SolaraViz(DummyModel, components=[], model_params={}), handle_error=False
        )
    assert (
        "Did you mean: SolaraViz(DummyModel(), ...) instead of SolaraViz(DummyModel, ...)?"
        in str(exc_info.value)
    )

    reactive_model = solara.reactive(DummyModel)
    with pytest.raises(TypeError, match="initialized model instance") as exc_info:
        solara.render(
            SolaraViz(reactive_model, components=[], model_params={}),
            handle_error=False,
        )
    assert (
        "Did you mean: SolaraViz(DummyModel(), ...) instead of SolaraViz(DummyModel, ...)?"
        in str(exc_info.value)
    )

    with pytest.raises(TypeError, match="SpaceRenderer"):
        solara.render(SolaraViz(DummyModel(), SpaceRenderer), handle_error=False)


def test_solara_viz_accepts_model_instance():
    """Verify an instantiated model passes the instance validation check."""
    model_instance = DummyModel()
    solara.render(
        SolaraViz(model_instance, components=[], model_params={}), handle_error=False
    )

    reactive_model = solara.reactive(model_instance)
    solara.render(
        SolaraViz(reactive_model, components=[], model_params={}), handle_error=False
    )


def test_interval_sliders_show_the_intervals_in_use():
    """A slider shows its value rounded to min + k * step, so the intervals must fit."""
    model = DummyModel()

    @solara.component
    def Page():
        # The controls are in the sidebar, which needs an AppLayout
        with solara.AppLayout():
            SolaraViz(model, components=[], render_interval=10, play_interval=100)

    _, rc = solara.render(Page(), handle_error=False)

    for label, value in [("Render Interval (steps)", 10), ("Play Interval (ms)", 100)]:
        slider = rc.find(vw.Slider, label=label).widget
        assert slider.v_model == value
        assert (value - slider.min) % slider.step == 0


def test_step_button_stops_when_model_stops():
    """Step with render_interval > 1 must not step past model.stop()."""

    class StoppingModel(mesa.Model):
        def __init__(self):
            super().__init__(rng=42)
            self.step_calls = 0

        def step(self):
            self.step_calls += 1
            if self.step_calls >= 3:
                self.stop()

    model = StoppingModel()

    @solara.component
    def Page():
        ModelController(
            solara.reactive(model),
            render_interval=solara.reactive(10),
            play_interval=solara.reactive(100),
            use_threads=solara.reactive(False),
        )

    _, rc = solara.render(Page(), handle_error=False)
    rc.find(vw.Btn, children=["Step"]).widget.click()

    assert model.step_calls == 3
    assert model.stopped


class FailingModel(mesa.Model):
    """Model whose second step raises an error."""

    def __init__(self):  # noqa: D107
        super().__init__(rng=42)
        self.step_calls = 0

    def step(self):  # noqa: D102
        self.step_calls += 1
        if self.step_calls == 2:
            raise ValueError("boom")


def _render_controller(model, **kwargs):
    if not isinstance(model, solara.Reactive):
        model = solara.reactive(model)
    _, rc = solara.render(
        ModelController(
            model,
            render_interval=solara.reactive(1),
            play_interval=solara.reactive(1),
            use_threads=solara.reactive(False),
            **kwargs,
        ),
        handle_error=False,
    )
    return rc


def _button(rc, label):
    return rc.find(vw.Btn, children=[label]).widget


@pytest.mark.parametrize(
    ("settings", "expected_time"),
    [
        ({}, 1.0),
        ({"play_interval": 100, "render_interval": 2, "use_threads": False}, 2.0),
    ],
)
def test_model_controller_step_with_plain_playback_settings(settings, expected_time):
    """Step advances by the default or supplied render interval."""
    model = solara.reactive(DummyModel())
    _, rc = solara.render(ModelController(model, **settings), handle_error=False)
    try:
        _button(rc, "Step").click()
        assert model.value.time == expected_time
        assert not rc.find(vw.Alert).widgets
    finally:
        rc.close()


def test_model_controller_shows_error_from_step_button():
    """An error after clicking Step is shown, and only Reset goes on from there."""
    model = FailingModel()
    rc = _render_controller(model)

    _button(rc, "Step").click()
    assert len(rc.find(vw.Alert)) == 0
    _button(rc, "Step").click()
    assert rc.find(vw.Alert).widget.children == ["error in step: boom"]
    # the model can't go on from an undefined state
    assert _button(rc, "Step").disabled
    assert _button(rc, "▶").disabled
    assert not _button(rc, "Reset").disabled

    _button(rc, "Reset").click()
    assert len(rc.find(vw.Alert)) == 0
    assert not _button(rc, "Step").disabled
    assert not _button(rc, "▶").disabled


def test_model_controller_pauses_after_error_while_playing():
    """An error while playing is shown, and only Reset goes on from there."""
    rc = _render_controller(FailingModel())
    _button(rc, "▶").click()

    # the model is played in a thread, which also draws the result
    def wait_until(condition):
        deadline = time.monotonic() + 10
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.01)
        return condition()

    assert wait_until(lambda: len(rc.find(vw.Btn, children=["▶"], disabled=True)))
    assert rc.find(vw.Alert).widget.children == ["error in step: boom"]
    assert _button(rc, "Step").disabled
    assert not _button(rc, "Reset").disabled

    _button(rc, "Reset").click()
    assert wait_until(lambda: len(rc.find(vw.Alert)) == 0)
    assert wait_until(lambda: not _button(rc, "▶").disabled)
    assert not _button(rc, "Step").disabled


class ScenarioModel(mesa.Model):
    """Model that gets its seed from its scenario, as the example apps do."""

    def __init__(self, scenario: Scenario = Scenario):  # noqa: D107
        super().__init__(scenario=scenario)


# what the "Random Seed" text box of the example apps passes for 42.0, -5, abc and ""
@pytest.mark.parametrize("seed", [42.0, -5, "abc", ""])
def test_model_controller_shows_error_from_reset(seed):
    """A model that can't be created on Reset is shown as an error, and the page stays."""
    model = solara.reactive(ScenarioModel())
    current = model.value
    parameters = solara.reactive({"rng": seed})
    rc = _render_controller(model, model_parameters=parameters)

    _button(rc, "Reset").click()
    assert rc.find(vw.Alert).widget.children[0].startswith("error in reset: ")
    assert model.value is current
    # as after an error in a step, only Reset goes on from here
    assert _button(rc, "Step").disabled
    assert _button(rc, "▶").disabled
    assert not _button(rc, "Reset").disabled

    parameters.value = {"rng": 7}
    _button(rc, "Reset").click()
    assert len(rc.find(vw.Alert)) == 0
    assert model.value is not current
    # the new model got the corrected seed
    seeded = ScenarioModel(Scenario(rng=7))
    assert model.value.rng.random() == seeded.rng.random()
    assert not _button(rc, "Step").disabled
    assert not _button(rc, "▶").disabled


def test_command_console_uses_new_model_after_reset(monkeypatch):
    """After Reset, ``model`` in the CommandConsole is the model shown in the UI."""
    consoles = []

    class RecordingConsoleManager(ConsoleManager):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            consoles.append(self)

    monkeypatch.setattr(command_console, "ConsoleManager", RecordingConsoleManager)

    model = solara.reactive(mesa.Model(rng=42))

    @solara.component
    def Page():
        # Same wiring as the SolaraViz sidebar
        ModelController(
            model,
            model_parameters=solara.reactive({}),
            render_interval=solara.reactive(1),
            play_interval=solara.reactive(100),
            use_threads=solara.reactive(False),
        )
        CommandConsole(model.value)

    _, rc = solara.render(Page(), handle_error=False)
    console = consoles[-1]
    console.execute_code("x = 1", lambda _: None)

    old_model = model.value
    rc.find(vw.Btn, children=["Reset"]).widget.click()
    assert model.value is not old_model

    console.execute_code("result = model", lambda _: None)
    assert console.console.locals["result"] is model.value
    # the console itself is kept, with the user's variables
    assert len(consoles) == 1
    assert console.console.locals["x"] == 1


def test_console_manager_set_model_without_initial_locals():
    """set_model works when the console starts with no model or imports."""
    console = ConsoleManager()
    model = mesa.Model(rng=42)
    console.set_model(model)
    console.execute_code("result = model", lambda _: None)
    assert console.console.locals["result"] is model


def test_format_command_html_escapes_html_and_preserves_indentation():
    """format_command_html must escape HTML special characters and keep indentation."""
    entry = ConsoleEntry(
        command='for a in agents:\n    if a.x<5 and a.y>0 & 1:\n        print("<b>ok</b>")'
    )
    html = format_command_html(entry)

    assert "a.x&lt;5&nbsp;and&nbsp;a.y&gt;0&nbsp;&amp;&nbsp;1:" in html
    assert "&nbsp;&nbsp;&nbsp;&nbsp;if&nbsp;" in html
    assert (
        '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;print("&lt;b&gt;ok&lt;/b&gt;")'
        in html
    )
    assert "<b>" not in html


def test_console_entries_escape_angle_brackets():
    """Commands and output are escaped, because solara.HTML shows them as they are."""
    entry = ConsoleEntry(command="x<y and y>z", output="<Agent>\n")
    html = format_command_html(entry) + format_output_html(entry)
    assert "x&lt;y" in html
    assert "y&gt;z" in html
    assert "&lt;Agent&gt;" in html


def test_console_entries_readable_in_dark_theme():
    """Console entries must not draw theme-colored text on a solid light background.

    The text color comes from the theme (white in dark mode), so any background
    behind it has to be translucent to stay readable in both themes.
    """
    entry = ConsoleEntry(command="model.time", output="3.0")
    raw_html = format_command_html(entry) + format_output_html(entry)

    backgrounds = re.findall(r"background-color:\s*([^;]+);", raw_html)
    assert backgrounds  # commands are still highlighted
    for background in backgrounds:
        assert background.startswith("rgba(") or background == "transparent"


def test_console_entries_keep_their_styles(monkeypatch):
    """The browser gets the inline styles, so errors are red and output is monospaced."""
    console = ConsoleManager()
    console.execute_code("1 / 0", lambda _: None)
    monkeypatch.setattr(command_console, "ConsoleManager", lambda **_: console)

    _, rc = solara.render(CommandConsole(), handle_error=False)
    try:
        entries = rc.find(solara.widgets.HTML).widgets
        rendered = "".join(entry.unsafe_innerHTML or "" for entry in entries)
        assert "ZeroDivisionError" in rendered
        assert "color: #ff3860;" in rendered
        assert "monospace" in rendered
    finally:
        rc.close()


def test_copy_renderer_keeps_setup_kwargs():
    """Reset rebuilds the renderer with copy_renderer, which must keep the setup kwargs."""
    model = mesa.Model(rng=42)
    model.grid = OrthogonalMooreGrid((5, 5), random=random.Random(42))

    renderer = (
        SpaceRenderer(model, backend="matplotlib")
        .setup_structure(color="red")
        .setup_agents(lambda _: AgentPortrayalStyle(), cmap="viridis")
    )
    new_renderer = copy_renderer(renderer, model)

    assert new_renderer.draw_space_kwargs == {"color": "red"}
    assert new_renderer.draw_agent_kwargs == {"cmap": "viridis"}

    # the copies should not share the same dict with the original renderer
    assert new_renderer.draw_space_kwargs is not renderer.draw_space_kwargs
    assert new_renderer.draw_agent_kwargs is not renderer.draw_agent_kwargs


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_solara_viz_population_recovery(backend):
    """SolaraViz must recover agent rendering after population drops to zero."""

    class PopulationRecoveryModel(mesa.Model):
        def __init__(self):
            super().__init__(rng=42)
            self.grid = OrthogonalMooreGrid((5, 5), random=self.random)
            # Step 0: start with 1 agent
            agent = CellAgent(self)
            agent.cell = self.grid[(1, 1)]
            self.step_idx = 0

        def step(self):
            self.step_idx += 1
            if self.step_idx == 1:
                # Step 1: population drops to 0
                for a in list(self.agents):
                    a.remove()
            elif self.step_idx == 2:
                # Step 2: population recovers / respawns
                agent = CellAgent(self)
                agent.cell = self.grid[(2, 2)]

    model = PopulationRecoveryModel()
    renderer = (
        SpaceRenderer(model, backend=backend)
        .setup_agents(lambda _: AgentPortrayalStyle(color="red"))
        .render()
    )

    # Step 0: initial render with 1 agent
    solara.render(SolaraViz(model, renderer, components=[]), handle_error=False)
    assert len(model.agents) == 1
    assert renderer.agent_mesh is not None

    # Step 1: population drops to 0
    model.run_for(1)
    assert len(model.agents) == 0
    solara.render(SolaraViz(model, renderer, components=[]), handle_error=False)
    assert renderer.agent_mesh is None

    # Without setup_agents, no agents are drawn
    no_agents_renderer = SpaceRenderer(model, backend=backend).render()
    solara.render(
        SolaraViz(model, no_agents_renderer, components=[]), handle_error=False
    )
    assert no_agents_renderer.agent_mesh is None

    # Step 2: population recovers
    model.run_for(1)
    assert len(model.agents) == 1
    solara.render(SolaraViz(model, renderer, components=[]), handle_error=False)
    if backend == "matplotlib":
        collections = renderer.canvas.collections
        assert any(len(c.get_offsets()) > 0 for c in collections)
    else:
        assert renderer.agent_mesh is not None


def test_post_process_reapplied_on_rerender():
    """post_process overlays survive re-renders of the matplotlib space (#4296)."""
    model = mesa.Model(rng=42)
    model.grid = OrthogonalMooreGrid((5, 5), torus=True, random=model.random)

    renderer = SpaceRenderer(model, backend="matplotlib")
    renderer.post_process = lambda ax: ax.axhline(2, color="red")

    for _ in range(3):
        SpaceRendererComponent.f(model, renderer, [])
        assert len(renderer.canvas.lines) == 1


def test_post_process_texts_not_duplicated_on_rerender():
    """Text overlays are re-applied, not duplicated, on re-render (#4296)."""
    model = mesa.Model(rng=42)
    model.grid = OrthogonalMooreGrid((5, 5), torus=True, random=model.random)

    renderer = SpaceRenderer(model, backend="matplotlib")
    renderer.post_process = lambda ax: ax.annotate("target", xy=(2, 2))

    for _ in range(3):
        SpaceRendererComponent.f(model, renderer, [])
        assert len(renderer.canvas.texts) == 1


def test_grid_cards_scale_images_to_fit():
    """Images in the default grid cards must be constrained to their card."""

    class EmptyModel(mesa.Model):
        def __init__(self):
            super().__init__(rng=42)

    def Text(model):
        return solara.Text("component")

    _, rc = solara.render(
        SolaraViz(EmptyModel(), components=[Text]), handle_error=False
    )

    css = [
        str(widget.template)
        for widget in rc.find(ipyvue.VueTemplate).widgets
        if ".vgl-item img, .vue-grid-item img" in str(widget.template)
    ]
    assert len(css) == 1
    assert "max-height: 100%" in css[0]
    assert "max-width: 100%" in css[0]
    assert "object-fit: contain" in css[0]


def test_fit_plot_size_keeps_the_ratio_in_the_room_left_by_axes_and_legend():
    """The plot is the largest rectangle with the space's ratio that fits."""
    # A 450x350 plot drawn in a 547x392 chart leaves 97 px and 42 px for the extras.
    chart, plot = (547, 392), (450, 350)

    # Height limits a square plot: 390 - 42 = 348 px.
    assert _fit_plot_size((456, 390), chart, plot, 1.0) == (348, 348)
    # Width limits it: 300 - 97 = 203 px.
    assert _fit_plot_size((300, 390), chart, plot, 1.0) == (203, 203)
    # A wide space is limited by width, a tall one by height.
    assert _fit_plot_size((600, 600), chart, plot, 3.0) == (503, 168)
    assert _fit_plot_size((600, 600), chart, plot, 0.5) == (279, 558)
    # Without a ratio the plot fills the room.
    assert _fit_plot_size((600, 500), chart, plot, None) == (503, 458)
    # A card too small for the extras still gets a drawable plot.
    assert _fit_plot_size((10, 10), chart, plot, 1.0) == (50, 50)


def test_space_renderer_component_sizes_altair_chart_from_state():
    """The Altair chart is drawn at an explicit plot size, so nothing is scaled."""

    class GridModel(mesa.Model):
        def __init__(self):
            super().__init__(rng=42)
            self.grid = OrthogonalMooreGrid((4, 2), torus=False, random=self.random)

    model = GridModel()
    renderer = SpaceRenderer(model, backend="altair").setup_structure().render()
    _, rc = solara.render(
        SpaceRendererComponent(model, renderer, []), handle_error=False
    )
    (chart,) = rc.find(VegaLite).widgets
    # The first draw uses the drawer's size, in the proportions of the space.
    assert (chart.spec["width"], chart.spec["height"]) == (450, 225)
    assert chart.spec.get("autosize") is None


@pytest.mark.parametrize("with_structure", [True, False])
def test_space_renderer_component_scales_markers_with_the_plot(mocker, with_structure):
    """Markers keep their size compared to a cell when the plot is resized."""
    model = mesa.Model(rng=42)
    model.grid = OrthogonalMooreGrid((4, 4), random=model.random)
    CellAgent(model).cell = model.grid[(0, 0)]
    renderer = SpaceRenderer(model, backend="altair")
    if with_structure:
        renderer.setup_structure()
    renderer.setup_agents(lambda _: AgentPortrayalStyle(size=50)).render()

    zooms = {}
    for width in (224, 448, 896):
        mocker.patch.object(
            renderer.space_drawer, "get_chart_size", return_value=(width, width)
        )
        _, rc = solara.render(
            SpaceRendererComponent(model, renderer, []), handle_error=False
        )
        (chart,) = rc.find(VegaLite).widgets
        assert chart.spec["width"] == width
        (param,) = chart.spec["params"]
        zooms[width] = param["value"]
        rc.close()

    assert zooms == pytest.approx({224: 0.5, 448: 1, 896: 2})


def test_space_renderer_component_keeps_params_from_post_process():
    """Only the marker zoom is replaced when the chart is resized."""
    model = mesa.Model(rng=42)
    model.grid = OrthogonalMooreGrid((4, 4), random=model.random)
    CellAgent(model).cell = model.grid[(0, 0)]
    renderer = SpaceRenderer(model, backend="altair").setup_agents(
        lambda _: AgentPortrayalStyle(size=50)
    )
    renderer.post_process = lambda chart: chart.add_params(
        alt.param(name="mine", value=3)
    )
    renderer.render()
    _, rc = solara.render(
        SpaceRendererComponent(model, renderer, []), handle_error=False
    )
    (chart,) = rc.find(VegaLite).widgets
    params = {param["name"]: param["value"] for param in chart.spec["params"]}
    assert params["mine"] == 3
    assert set(params) == {"mine", "marker_zoom"}


def test_space_renderer_component_draws_concat_charts_as_they_are():
    """A post_process chart that is not a single or layered chart is not resized."""

    class GridModel(mesa.Model):
        def __init__(self):
            super().__init__(rng=42)
            self.grid = OrthogonalMooreGrid((4, 2), torus=False, random=self.random)

    model = GridModel()
    renderer = SpaceRenderer(model, backend="altair").setup_structure().render()
    renderer.post_process = lambda chart: alt.hconcat(chart, chart)
    _, rc = solara.render(
        SpaceRendererComponent(model, renderer, []), handle_error=False
    )
    (chart,) = rc.find(VegaLite).widgets
    assert "hconcat" in chart.spec
    assert "width" not in chart.spec


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_plot_component_draws_grid_in_both_backends(backend, mocker):
    """grid=True draws grid lines with either backend."""
    model = mesa.Model(rng=1)
    model.datacollector = mesa.DataCollector(model_reporters={"Balance": "balance"})
    model.balance = 37
    model.datacollector.collect(model)

    post_process = mocker.Mock(side_effect=lambda canvas: canvas)
    plot, _ = make_plot_component(
        "Balance", backend=backend, post_process=post_process, grid=True
    )
    _, context = solara.render(plot(model), handle_error=False)
    context.close()

    canvas = post_process.call_args.args[0]
    if backend == "matplotlib":
        lines = canvas.xaxis.get_gridlines() + canvas.yaxis.get_gridlines()
        assert lines
        assert all(line.get_visible() for line in lines)
    else:
        encoding = canvas.to_dict()["encoding"]
        assert encoding["x"]["axis"]["grid"] is True
        assert encoding["y"]["axis"]["grid"] is True


@pytest.mark.parametrize("restore_grid", [False, True])
def test_matplotlib_plot_grid_overrides_style_before_post_process(restore_grid):
    """grid=False hides style gridlines, but post_process can restore them."""
    model = mesa.Model(rng=1)
    model.datacollector = mesa.DataCollector(model_reporters={"Balance": "balance"})
    model.balance = 37
    model.datacollector.collect(model)
    axes = []

    def post_process(ax):
        axes.append(ax)
        if restore_grid:
            ax.grid(True)

    plot, _ = make_plot_component(
        "Balance", backend="matplotlib", grid=False, post_process=post_process
    )
    with plt.rc_context({"axes.grid": True}):
        _, context = solara.render(plot(model), handle_error=False)
        context.close()

    ax = axes[-1]
    for lines in (ax.get_xgridlines(), ax.get_ygridlines()):
        assert lines
        assert all(line.get_visible() == restore_grid for line in lines)


def test_altair_plot_component_warns_that_save_format_is_unused():
    """save_format only applies with Matplotlib, so Altair warns instead of failing."""
    with pytest.warns(UserWarning, match="save_format is unused"):
        make_plot_component("Balance", backend="altair", save_format="svg")


def test_console_history_after_reexecuting_command():
    """Recall the latest command after executing a recalled one."""
    console = ConsoleManager(model=mesa.Model(rng=42))
    recalled = []

    console.execute_code("model.time", lambda _: None)
    console.execute_code("model.run_for(1)", lambda _: None)

    console.prev_command("", recalled.append)
    assert recalled[-1] == "model.run_for(1)"

    console.execute_code(recalled[-1], lambda _: None)
    console.prev_command("", recalled.append)

    assert recalled[-1] == "model.run_for(1)"


def test_console_history_restores_current_input_after_execution():
    """Restore the new draft after navigating command history."""
    console = ConsoleManager(model=mesa.Model(rng=42))
    recalled = []

    console.execute_code("model.time", lambda _: None)
    console.prev_command("old draft", recalled.append)
    console.execute_code(recalled[-1], lambda _: None)

    console.prev_command("new draft", recalled.append)
    assert recalled[-1] == "model.time"

    console.next_command(recalled.append)
    assert recalled[-1] == "new draft"


@pytest.mark.parametrize(
    "commands",
    [
        [
            "print(model.wealth); model.population",
        ],
        [
            "if True:",
            "    print(model.wealth)",
            "    model.population",
            "",
        ],
        [
            "(",
            "    print(model.wealth), model.population)",
        ],
    ],
    ids=["single-line", "multiline-blank", "multiline-expression"],
)
def test_console_preserves_stdout_and_stderr(commands):
    """Preserve normal output when a command also produces an error."""
    model = mesa.Model(rng=42)
    model.wealth = 100
    console = ConsoleManager(model=model)

    for command in commands:
        console.execute_code(command, lambda _: None)

    entry = console.get_entries()[-1]

    assert "100\n" in entry.output
    assert "AttributeError" in entry.output
    assert entry.is_error


def test_console_multiline_completion_triggers_force_update(monkeypatch):
    """Completing a buffered multi-line block triggers a UI refresh."""
    model = mesa.Model(rng=42)
    console = ConsoleManager(model=model)
    updates = 0

    def fake_force_update():
        nonlocal updates
        updates += 1

    monkeypatch.setattr(command_console, "force_update", fake_force_update)

    console.execute_code("for _ in range(3):", lambda _: None)
    console.execute_code("    model.run_for(1)", lambda _: None)
    updates_before_completion = updates

    console.execute_code("", lambda _: None)

    assert model.time == 3.0
    assert updates == updates_before_completion + 1


@pytest.mark.parametrize("special_cmd", ["tips", "history", "cls"])
@pytest.mark.parametrize("blank_line", [False, True])
def test_console_special_commands_mid_block_preserve_history(special_cmd, blank_line):
    """Special commands inside a multi-line block do not corrupt history."""
    model = mesa.Model(rng=42)
    console = ConsoleManager(model=model)

    console.execute_code("msg = '''", lambda _: None)
    if blank_line:
        console.execute_code("", lambda _: None)
    console.execute_code(special_cmd, lambda _: None)
    console.execute_code("'''", lambda _: None)

    entries = console.get_entries()
    assert len(entries) == 1
    assert not entries[0].is_continuation
    assert not entries[0].is_error
    prefix = "\n" if blank_line else ""
    assert entries[0].command == f"msg = '''\n{prefix}{special_cmd}\n'''"
    assert console.locals_dict["msg"] == f"\n{prefix}{special_cmd}\n"

    if special_cmd == "cls":
        console.execute_code("cls", lambda _: None)
        assert console.get_entries() == []


def test_console_blank_line_inside_multiline_expression():
    """Keep a pending expression intact until Python finishes executing it."""
    model = mesa.Model(rng=42)
    console = ConsoleManager(model=model)
    commands = [
        "model.parameters = {",
        "    'width': 20,",
        "",
        "    'height': 10,",
        "}",
    ]

    for command in commands[:-1]:
        console.execute_code(command, lambda _: None)
        assert console.get_entries()[-1].is_continuation

    console.execute_code(commands[-1], lambda _: None)

    assert model.parameters == {"width": 20, "height": 10}
    entries = console.get_entries()
    assert len(entries) == 1
    assert entries[0].command == "\n".join(commands)
    assert not entries[0].is_continuation
    assert not entries[0].is_error


def test_console_exit_shows_as_an_error():
    """exit() can't close the browser console, so it shows as an error."""
    model = mesa.Model(rng=42)
    console = ConsoleManager(model=model)
    inputs = []

    console.execute_code("exit()", inputs.append)
    console.execute_code("model.run_for(1)", inputs.append)

    exit_entry, step_entry = console.get_entries()
    assert exit_entry.is_error
    assert "SystemExit" in exit_entry.output
    assert not step_entry.is_error
    assert model.time == 1.0
    assert inputs == ["", ""]


PLOT_COMPONENTS = {"matplotlib": PlotMatplotlib, "altair": PlotAltair}


class _Model(mesa.Model):
    """Collects Wolves and Sheep, never Grass, like wolf_sheep with grass off."""

    def __init__(self):
        super().__init__(rng=42)
        self.wolves = 10
        self.sheep = 100
        self.datacollector = mesa.DataCollector(
            model_reporters={
                "Wolves": lambda m: m.wolves,
                "Sheep": lambda m: m.sheep,
            }
        )
        for _ in range(5):
            self.datacollector.collect(self)


@pytest.fixture
def model():
    """A model whose collector has no Grass column."""
    return _Model()


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_missing_measure_raises(model, backend):
    """A measure that was never collected raises instead of being skipped."""
    plot_component = PLOT_COMPONENTS[backend]
    with pytest.raises(KeyError, match="Measure 'Grass' is not in the collected data"):
        plot_component.f(model, "Grass")


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_error_lists_the_collected_measures(model, backend):
    """The error names the measures that do exist, not just the missing one."""
    plot_component = PLOT_COMPONENTS[backend]
    with pytest.raises(KeyError, match=r"Collected measures: Sheep, Wolves\."):
        plot_component.f(model, "Grass")


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_dict_with_one_missing_measure_raises(model, backend):
    """A dict of measures raises for the one that was never collected."""
    plot_component = PLOT_COMPONENTS[backend]
    with pytest.raises(KeyError, match="Measure 'Grass'"):
        plot_component.f(
            model, {"Wolves": "tab:orange", "Sheep": "tab:cyan", "Grass": "tab:green"}
        )


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_list_with_one_missing_measure_raises(model, backend):
    """A list of measures raises for the one that was never collected."""
    plot_component = PLOT_COMPONENTS[backend]
    with pytest.raises(KeyError, match="Measure 'Grass'"):
        plot_component.f(model, ["Wolves", "Grass"])


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_no_error_when_every_measure_is_collected(model, backend):
    """Nothing fails when the measures all exist."""
    plot_component = PLOT_COMPONENTS[backend]
    plot_component.f(model, ["Wolves", "Sheep"])


def _find_chart_fit(rc):
    """Return the widgets that measure the card of a chart."""
    widgets = rc.find(ipyvue.VueTemplate).widgets
    return [widget for widget in widgets if hasattr(widget, "vue_measured")]


def test_altair_plot_shrinks_to_fit_its_card(model):
    """A plot keeps its own size, except where its card has less room."""
    _, rc = solara.render(PlotAltair(model, ["Wolves", "Sheep"]), handle_error=False)
    (chart_fit,) = _find_chart_fit(rc)

    def get_size():
        spec = rc.find(VegaLite).widget.spec
        return spec["width"], spec["height"]

    assert get_size() == (450, 350)
    # The axes and the legend take 80 px of the width and 47 px of the height
    for card, expected in [
        ((456, 390), (376, 343)),
        ((733, 390), (450, 343)),
        ((733, 600), (450, 350)),
    ]:
        width, height = get_size()
        chart_fit.vue_measured({"card": card, "chart": (width + 80, height + 47)})
        assert get_size() == expected


@pytest.mark.parametrize(
    "post_process",
    [lambda c: c.properties(width="container"), lambda c: alt.hconcat(c, c)],
    ids=["container", "hconcat"],
)
def test_altair_plot_without_a_size_is_not_fitted(model, post_process):
    """A chart that sizes itself, or that has several plots, is drawn as it is."""
    _, rc = solara.render(
        PlotAltair(model, "Sheep", post_process=post_process), handle_error=False
    )
    assert len(rc.find(VegaLite).widgets) == 1
    assert not _find_chart_fit(rc)


@pytest.mark.parametrize("secondary_y", ["Sheep", ["Sheep"]])
def test_plot_secondary_y_matplotlib(model, secondary_y):
    """The sheep get the right axis, and no two lines share a color."""
    axes = []
    plot, _ = make_plot_component(
        ["Sheep", "Wolves"], post_process=axes.append, secondary_y=secondary_y
    )
    solara.render(plot(model), handle_error=False)

    left, right = axes[-1].figure.axes
    (wolves,), (sheep,) = left.lines, right.lines
    assert set(wolves.get_ydata()) == {10}
    assert set(sheep.get_ydata()) == {100}
    assert (sheep.get_color(), wolves.get_color()) == ("C0", "C1")
    assert (left.get_ylabel(), right.get_ylabel()) == ("Wolves", "Sheep")
    legend = [text.get_text() for text in left.get_legend().get_texts()]
    assert legend == ["Wolves", "Sheep"]


def test_plot_secondary_y_altair(model):
    """Each axis is a layer with its own scale, and they share the colors."""
    plot, _ = make_plot_component(
        ["Sheep", "Wolves"], backend="altair", secondary_y="Sheep"
    )
    _, rc = solara.render(plot(model), handle_error=False)

    spec = rc.find(VegaLite).widget.spec
    left, right = spec["layer"]
    assert left["transform"][0]["filter"]["oneOf"] == ["Wolves"]
    assert right["transform"][0]["filter"]["oneOf"] == ["Sheep"]
    assert right["encoding"]["y"]["axis"]["orient"] == "right"
    assert left["encoding"]["color"] == right["encoding"]["color"]
    assert spec["resolve"]["scale"]["y"] == "independent"
    # Zooming would only change the left axis, so it leaves both as they are
    assert spec["params"][0]["select"]["encodings"] == ["x"]


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
@pytest.mark.parametrize(
    ("secondary_y", "message"),
    [
        ("Shep", "'Shep', which isn't one of the measures"),
        (["Wolves", "Sheep"], "can't have all measures"),
    ],
)
def test_plot_secondary_y_wrong_measures(model, backend, secondary_y, message):
    """A typo in a name raises, and so does a plot with nothing on the left."""
    plot, _ = make_plot_component(
        ["Wolves", "Sheep"], backend=backend, secondary_y=secondary_y
    )
    with pytest.raises(ValueError, match=message):
        solara.render(plot(model), handle_error=False)


def test_plot_component_is_built_from_the_measures():
    """make_plot_component hands the measures to the plot component."""
    plot, _ = make_plot_component(["Wolves", "Sheep"], backend="matplotlib")
    assert plot(_Model()) is not None


def test_altair_property_layers_draw_below_grid():
    """Opaque property layers must not cover grid boundaries or agents."""
    model = mesa.Model(rng=42)
    model.grid = OrthogonalMooreGrid((4, 4), random=model.random)
    model.grid.create_property_layer("temperature", default_value=1.0)
    CellAgent(model).cell = model.grid[(1, 1)]

    renderer = SpaceRenderer(model, backend="altair")
    renderer.setup_property_layer(
        PropertyLayerStyle(colormap="viridis", alpha=1, vmin=0, vmax=1)
    )
    renderer.setup_agents(lambda _: AgentPortrayalStyle())
    renderer.render()

    _, rc = solara.render(
        SpaceRendererComponent(model, renderer, []),
        handle_error=False,
    )
    try:
        (chart,) = rc.find(VegaLite).widgets
        layers = chart.spec["layer"]

        assert layers[0]["layer"][0]["mark"]["type"] == "rect"
        assert layers[1]["mark"]["type"] == "rule"
        assert layers[2]["mark"]["type"] == "point"
    finally:
        rc.close()


def _contains_rect_layer(node):
    """Return whether a Vega-Lite spec or any sub-layer defines a rect mark."""
    return node.get("mark", {}).get("type") == "rect" or any(
        _contains_rect_layer(layer) for layer in node.get("layer", [])
    )


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
@pytest.mark.parametrize("initially_visible", [False, True])
def test_solara_viz_property_layer_visibility_recovers(backend, initially_visible):
    """A flood overlay must reappear when water returns after a dry step."""

    class FloodModel(mesa.Model):
        def __init__(self):
            super().__init__(rng=42)
            self.grid = OrthogonalMooreGrid((4, 4), random=self.random)
            self.grid.create_property_layer(
                "water", default_value=float(initially_visible)
            )

        def step(self):
            water = self.grid.property_layers["water"]
            water.fill(0.0 if water.any() else 1.0)

    model = FloodModel()

    def property_layer_portrayal(name):
        if model.grid.property_layers[name].any():
            return PropertyLayerStyle(colormap="Blues", vmin=0, vmax=1, colorbar=False)
        return None

    renderer = (
        SpaceRenderer(model, backend=backend)
        .setup_property_layer(property_layer_portrayal)
        .render()
    )

    _, rc = solara.render(SolaraViz(model, renderer), handle_error=False)

    def has_overlay():
        if backend == "matplotlib":
            return bool(renderer.canvas.images)
        return _contains_rect_layer(rc.find(VegaLite).widget.spec)

    try:
        assert has_overlay() == initially_visible
        for _ in range(3):
            model.run_for(1)
            force_update()
            assert has_overlay() == bool(model.grid.property_layers["water"].any())
    finally:
        rc.close()


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_solara_viz_draws_property_layer_configured_after_render(backend):
    """SolaraViz draws property layers configured after the initial render."""
    model = mesa.Model(rng=42)
    model.grid = OrthogonalMooreGrid((4, 4), random=model.random)
    model.grid.create_property_layer("water", default_value=1.0)

    renderer = SpaceRenderer(model, backend=backend).render()
    if backend == "matplotlib":
        assert len(renderer.canvas.images) == 0
    renderer.setup_property_layer(
        PropertyLayerStyle(colormap="Blues", vmin=0, vmax=1, colorbar=False)
    )

    _, rc = solara.render(SolaraViz(model, renderer), handle_error=False)
    try:
        if backend == "matplotlib":
            assert len(renderer.canvas.images) == 1
        else:
            assert _contains_rect_layer(rc.find(VegaLite).widget.spec)

        # Reconfiguring after a prior property-layer render invalidates the cache too.
        renderer.setup_property_layer(
            PropertyLayerStyle(colormap="Reds", vmin=0, vmax=1, colorbar=False)
        )
        force_update()
        if backend == "matplotlib":
            assert len(renderer.canvas.images) == 1
            assert renderer.canvas.images[0].get_cmap().name == "Reds"
        else:
            assert _contains_rect_layer(rc.find(VegaLite).widget.spec)
    finally:
        rc.close()


def test_play_button_shows_play_after_the_model_stops(mocker):
    """A model that stops while playing leaves the play button, not pause."""
    # the play loop redraws from its own thread, which could redraw other tests
    mocker.patch("mesa.visualization.solara_viz.force_update")

    class StopsAfterThree(mesa.Model):
        def step(self):
            if self.time == 3:
                self.stop()

    model = StopsAfterThree(rng=42)

    @solara.component
    def Page():
        ModelController(
            solara.reactive(model),
            play_interval=solara.reactive(1),
            render_interval=solara.reactive(1),
            use_threads=solara.reactive(False),
        )

    _, rc = solara.render(Page(), handle_error=False)
    try:
        rc.find(vw.Btn, children=["▶"]).widget.click()
        deadline = time.monotonic() + 30
        while rc.find(vw.Btn, children=["❚❚"]).widgets:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert model.time == 3
        play = rc.find(vw.Btn, children=["▶"]).widget
        assert play.disabled
        assert not rc.find(vw.Btn, children=["❚❚"]).widgets
    finally:
        rc.close()


@pytest.mark.parametrize("use_threads", [False, True])
def test_play_without_threads(mocker, use_threads):
    """In a browser (Pyodide) threads can't start, but play and pause still work."""
    mocker.patch("solara.util.has_threads", False)
    mocker.patch.object(
        threading.Thread, "start", side_effect=RuntimeError("can't start new thread")
    )
    task = mocker.patch("solara.lab.use_task")
    redraw = mocker.patch("mesa.visualization.solara_viz.force_update")
    model = DummyModel()
    _, rc = solara.render(
        ModelController(
            solara.reactive(model),
            render_interval=solara.reactive(1),
            play_interval=solara.reactive(1),
            use_threads=solara.reactive(use_threads),
        ),
        handle_error=False,
    )

    async def pause_after_three_steps(_):
        if model.time == 3:
            _button(rc, "❚❚").click()

    try:
        assert not rc.find(vw.Checkbox, label="Use Threads").widgets
        _button(rc, "▶").click()
        # Only for the play loop, since Solara's server also uses asyncio.sleep
        clock = mocker.patch("mesa.visualization.solara_viz.asyncio")
        clock.sleep = pause_after_three_steps
        # Run the play loop without an event loop, since it never really waits
        with pytest.raises(StopIteration):
            task.call_args.args[0]().send(None)
        assert model.time == 3
        assert redraw.call_count == 3
    finally:
        rc.close()


def test_replacing_a_playing_model(mocker):
    """A model that replaces a playing one starts paused, and the old one stops."""
    # the play loop redraws from its own thread, which could redraw other tests
    mocker.patch("mesa.visualization.solara_viz.force_update")
    old, new = DummyModel(), DummyModel()
    model = solara.reactive(old)

    @solara.component
    def Page():
        # The controls are in the sidebar, which needs an AppLayout
        with solara.AppLayout():
            SolaraViz(model.value, play_interval=1).key(str(model.value is old))

    _, rc = solara.render(Page(), handle_error=False)
    try:
        _button(rc, "▶").click()
        deadline = time.monotonic() + 30
        while old.time < 3:
            assert time.monotonic() < deadline
            time.sleep(0.01)

        model.value = new
        assert not _button(rc, "▶").disabled
        time.sleep(0.1)  # let a step that had already started finish
        stopped_at = old.time
        time.sleep(0.2)
        assert old.time == stopped_at
        assert new.time == 0
    finally:
        rc.close()


def test_playback_does_not_step_after_pause(mocker):
    """Pausing during the play interval must prevent further steps."""
    model = DummyModel()
    task = mocker.patch("solara.lab.use_task")

    @solara.component
    def Page():
        ModelController(
            solara.reactive(model),
            render_interval=solara.reactive(20),
            play_interval=solara.reactive(500),
            use_threads=solara.reactive(False),
        )

    _, rc = solara.render(Page(), handle_error=False)

    try:
        rc.find(vw.Btn, children=["▶"]).widget.click()
        playback = task.call_args.args[0]

        def pause_during_sleep(_):
            rc.find(vw.Btn, children=["❚❚"]).widget.click()

        clock = mocker.patch("mesa.visualization.solara_viz.time")
        clock.sleep.side_effect = pause_during_sleep

        playback()

        clock.sleep.assert_called_once_with(0.5)
        assert rc.find(vw.Btn, children=["▶"]).widget is not None
        assert model.time == 0

        # Manual stepping must still work after pausing.
        rc.find(vw.Btn, children=["Step"]).widget.click()
        assert model.time == 20
    finally:
        rc.close()


def test_pause_and_play_during_a_step_keeps_one_play_loop(mocker):
    """Pausing and playing again while a step runs leaves one loop stepping."""
    # the play loop redraws from its own thread, which could redraw other tests
    mocker.patch("mesa.visualization.solara_viz.force_update")

    class SlowModel(mesa.Model):
        def __init__(self):
            super().__init__(rng=42)
            self.gate = threading.Semaphore(0)
            self.entered = threading.Event()
            self.count_lock = threading.Lock()
            self.inside = self.most_inside = 0
            self.threads = []

        def step(self):
            with self.count_lock:
                self.inside += 1
                self.most_inside = max(self.most_inside, self.inside)
                self.threads.append(threading.get_ident())
            self.entered.set()
            self.gate.acquire()
            super().step()
            with self.count_lock:
                self.inside -= 1

    model = SlowModel()

    @solara.component
    def Page():
        ModelController(
            solara.reactive(model),
            play_interval=solara.reactive(1),
            render_interval=solara.reactive(1),
            use_threads=solara.reactive(False),
        )

    _, rc = solara.render(Page(), handle_error=False)
    try:
        rc.find(vw.Btn, children=["▶"]).widget.click()
        assert model.entered.wait(5)
        rc.find(vw.Btn, children=["❚❚"]).widget.click()
        rc.find(vw.Btn, children=["▶"]).widget.click()
        time.sleep(0.2)
        model.gate.release(10_000)
        time.sleep(0.2)
        rc.find(vw.Btn, children=["❚❚"]).widget.click()
        time.sleep(0.2)
    finally:
        model.gate.release(10_000)
        rc.close()

    assert model.most_inside == 1
    assert len(set(model.threads[1:])) == 1
    assert model.time == len(model.threads)


@pytest.mark.parametrize("use_threads", [False, True])
def test_pause_works_if_drawing_takes_longer_than_the_play_interval(use_threads):
    """The play loop waits while another thread, such as that of a click, draws."""
    model = solara.reactive(mesa.Model(rng=42))

    @solara.component
    def SlowPlot():
        update_counter.get()
        time.sleep(0.05)

    @solara.component
    def Page():
        ModelController(model, play_interval=20, use_threads=use_threads)
        SlowPlot()

    _, rc = solara.render(Page(), handle_error=False)
    _button(rc, "▶").click()
    # Draw the page in this thread, as a click can do. If the play loop kept changing
    # the page, this would never end, and Solara would raise a RuntimeError.
    force_update()
    _button(rc, "❚❚").click()
    rc.find(vw.Btn, children=["▶"]).wait_for(timeout=10)


@pytest.mark.parametrize("button", ["Step", "▶"])
def test_model_controller_advances_with_run_for(mocker, button):
    """The controls make time pass with run_for, not by calling the model's step."""
    # the play loop redraws from its own thread, which could redraw other tests
    mocker.patch("mesa.visualization.solara_viz.force_update")
    model = DummyModel()
    model.step = Mock()
    rc = _render_controller(model)
    try:
        _button(rc, button).click()
        deadline = time.monotonic() + 5
        while model.time == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        if button == "▶":
            _button(rc, "❚❚").click()
        assert model.time > 0
        model.step.assert_not_called()
    finally:
        rc.close()


@pytest.mark.parametrize("button", ["Step", "▶"])
def test_a_step_that_waited_does_not_run_on_a_stopped_model(mocker, button):
    """A click that waits for the running step does nothing if that stops the model."""
    # the play loop redraws from its own thread, which could redraw other tests
    mocker.patch("mesa.visualization.solara_viz.force_update")

    class StopsInFirstStep(mesa.Model):
        def __init__(self):
            super().__init__(rng=42)
            self.gate = threading.Event()
            self.entered = threading.Event()

        def step(self):
            self.entered.set()
            self.gate.wait(10)
            self.stop()

    model = StopsInFirstStep()

    @solara.component
    def Page():
        ModelController(
            solara.reactive(model),
            play_interval=solara.reactive(1),
            render_interval=solara.reactive(1),
            use_threads=solara.reactive(False),
        )

    _, rc = solara.render(Page(), handle_error=False)
    try:
        rc.find(vw.Btn, children=["▶"]).widget.click()
        assert model.entered.wait(5)
        rc.find(vw.Btn, children=["❚❚"]).widget.click()
        # Step waits in the click itself, so click from another thread
        click = threading.Thread(target=rc.find(vw.Btn, children=[button]).widget.click)
        click.start()
        time.sleep(0.2)
        model.gate.set()
        click.join(5)
        assert not click.is_alive()
        time.sleep(0.2)

        assert model.stopped
        assert model.time == 1
        assert not rc.find(vw.Alert).widgets
        assert rc.find(vw.Btn, children=["Step"]).widget.disabled
    finally:
        model.gate.set()
        rc.close()


@pytest.mark.parametrize(
    ("default", "entered", "expected"),
    [
        ("A123", "00123", "00123"),
        ("A123", "1e3", "1e3"),
        ("00100", "00123", "00123"),
        (42, "100", 100),
        (0.5, "0.25", 0.25),
    ],
)
def test_input_text_preserves_text_parameters(monkeypatch, default, entered, expected):
    """Text parameters retain their type while numeric inputs still convert."""
    widget = Mock()
    on_change = Mock()
    monkeypatch.setattr(solara, "InputText", widget)
    _, rc = solara.render(
        UserInputs({"parameter": {"type": "InputText", "value": default}}, on_change),
        handle_error=False,
    )
    try:
        widget.call_args.kwargs["on_value"](entered)
        on_change.assert_called_once_with("parameter", expected)
    finally:
        rc.close()


@pytest.mark.parametrize(
    "view",
    [
        {"stroke": "red", "strokeWidth": 4, "fill": "#eeeeee"},
        {"stroke": None},
        {"fill": "#eeeeee"},
    ],
)
def test_altair_post_process_preserves_view_configuration(view):
    """User-defined view properties take precedence over Mesa defaults."""
    model = mesa.Model(rng=42)
    model.grid = OrthogonalMooreGrid((4, 4), random=model.random)

    renderer = SpaceRenderer(model, backend="altair").render()
    renderer.post_process = lambda chart: chart.configure_view(**view)

    _, rc = solara.render(SpaceRendererComponent(model, renderer), handle_error=False)
    try:
        actual = rc.find(VegaLite).widget.spec["config"]["view"]
        expected = {"stroke": "black", "strokeWidth": 1.5, **view}
        for key, value in expected.items():
            assert actual[key] == value
    finally:
        rc.close()


def test_model_controller_reset_uses_explicit_scenario():
    """Reset uses the supplied scenario rather than the previous one."""

    class TestScenario(Scenario):
        population: int = 10

    model = solara.reactive(ScenarioModel(TestScenario(rng=1, population=10)))
    scenario = TestScenario(rng=2, population=50)
    rc = _render_controller(model, model_parameters={"scenario": scenario})

    try:
        _button(rc, "Reset").click()
        assert model.value.scenario is scenario
        assert model.value.scenario.population == 50
        assert model.value.rng.random() == ScenarioModel(scenario).rng.random()
    finally:
        rc.close()


@pytest.mark.parametrize(("overrides", "seed"), [({}, 42), ({"rng": 7}, 7)])
def test_model_controller_reset_explicit_scenario_rng(overrides, seed):
    """Reset preserves the explicit scenario's RNG unless overridden."""

    class Run(Scenario):
        population: int = 10

    model = solara.reactive(ScenarioModel(Run(rng=1)))
    params = {"scenario": Run(rng=42), "population": 50, **overrides}
    rc = _render_controller(model, model_parameters=params)

    try:
        _button(rc, "Reset").click()
        expected = ScenarioModel(Run(rng=seed, population=50))
        assert model.value.scenario.population == 50
        assert model.value.rng.bit_generator.state == expected.rng.bit_generator.state
    finally:
        rc.close()


@pytest.mark.parametrize("reset", [False, True])
def test_model_controller_does_not_step_stopped_model(reset):
    """Controls cannot advance a model that is already stopped."""

    class StoppedModel(mesa.Model):
        def __init__(self):
            super().__init__(rng=42)
            self.stop()

    model = solara.reactive(StoppedModel())
    rc = _render_controller(model)
    try:
        if reset:
            _button(rc, "Reset").click()
        step = _button(rc, "Step")
        assert step.disabled
        assert _button(rc, "▶").disabled
        assert not _button(rc, "Reset").disabled
        # Guard the model even when a queued click reaches the handler.
        step.click()
        assert model.value.time == 0
    finally:
        rc.close()


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
@pytest.mark.parametrize("mode", ["configured", "reconfigured", "copied"])
def test_space_renderer_draws_configured_structure(backend, mode):
    """Configured grid lines survive cache invalidation and renderer copying."""
    model = mesa.Model(rng=42)
    model.grid = OrthogonalMooreGrid((4, 4), random=model.random)
    renderer = SpaceRenderer(model, backend=backend)

    if mode != "configured":
        renderer.render()
    renderer.setup_structure(linewidth=2)
    if mode == "copied":
        renderer = copy_renderer(renderer, model)

    _, rc = solara.render(SpaceRendererComponent(model, renderer), handle_error=False)
    try:

        def check_grid(width):
            if backend == "matplotlib":
                assert len(renderer.canvas.collections) == 2
                for collection in renderer.canvas.collections:
                    assert list(collection.get_linewidths()) == [width]
            else:
                spec = rc.find(VegaLite).widget.spec
                assert spec["mark"]["type"] == "rule"
                assert spec["mark"]["strokeWidth"] == pytest.approx(width * 100 / 72)

        check_grid(2)
        renderer.setup_structure(linewidth=3)
        force_update()
        check_grid(3)
    finally:
        rc.close()


def test_solaraviz_factory_isolates_sessions():
    """Each SolaraViz session gets its own model and renderer from factories."""
    models = []
    renderers = []

    def make_model():
        m = mesa.Model(rng=42)
        m.grid = OrthogonalMooreGrid((4, 4), random=m.random)
        CellAgent(m).cell = m.grid[(0, 0)]
        models.append(m)
        return m

    def make_renderer(m):
        r = SpaceRenderer(m, backend="altair").setup_agents(
            lambda _a: AgentPortrayalStyle()
        )
        r.render()
        renderers.append(r)
        return r

    page = SolaraViz(make_model, make_renderer)
    _, rc1 = solara.render(solara.AppLayout(children=[page]), handle_error=False)
    _, rc2 = solara.render(solara.AppLayout(children=[page]), handle_error=False)
    try:
        assert len(models) == 2 and models[0] is not models[1]
        assert len(renderers) == 2 and renderers[0] is not renderers[1]
        assert renderers[0].space is models[0].grid
        assert renderers[1].space is models[1].grid

        _button(rc1, "Step").click()
        assert (models[0].time, models[1].time) == (1.0, 0.0)
    finally:
        rc1.close()
        rc2.close()


def test_solaraviz_reset_calls_factories_with_slider_values():
    """Opening and resetting call both factories with the current control values."""
    models = []
    renderer_models = []

    def make_model(n=1, size=4):
        m = mesa.Model(rng=42)
        m.grid = OrthogonalMooreGrid((size, size), random=m.random)
        for _ in range(n):
            CellAgent(m).cell = m.grid[(0, 0)]
        m.colors = dict.fromkeys(m.agents, "blue")
        models.append(m)
        return m

    def make_renderer(m):
        renderer_models.append(m)

        def portrayal(a):
            color = m.colors[a]
            return AgentPortrayalStyle(color="red" if m.time else color)

        r = SpaceRenderer(m, backend="altair").setup_agents(portrayal)
        r.render()
        return r

    def agent_colors(rc):
        spec = rc.find(VegaLite).widget.spec
        return {
            row["viz_fill_color"]
            for rows in spec.get("datasets", {}).values()
            for row in rows
            if "viz_fill_color" in row
        }

    page = SolaraViz(
        make_model,
        make_renderer,
        model_params={"n": Slider("n", 3, 1, 5), "size": 5},
    )
    _, rc = solara.render(solara.AppLayout(children=[page]), handle_error=False)
    try:
        assert len(models) == 1
        assert len(models[0].agents) == 3
        assert models[0].grid.dimensions == (5, 5)
        assert agent_colors(rc) == {"#0000ff"}

        _button(rc, "Step").click()
        assert models[0].time == 1.0
        assert agent_colors(rc) == {"#ff0000"}

        slider = next(w.widget for w in rc.find(vw.Slider) if w.widget.label == "n")
        slider.v_model = 5
        _button(rc, "Reset").click()

        assert len(models) == 2 and models[1] is not models[0]
        assert renderer_models == models
        assert len(models[1].agents) == 5
        assert models[1].grid.dimensions == (5, 5)
        assert models[1].time == 0.0
        assert agent_colors(rc) == {"#0000ff"}
    finally:
        rc.close()


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_space_renderer_without_structure_stays_empty(backend):
    """Redrawing does not add a structure when none has been requested."""
    model = mesa.Model(rng=42)
    model.grid = OrthogonalMooreGrid((4, 4), random=model.random)
    renderer = SpaceRenderer(model, backend=backend)
    _, rc = solara.render(SpaceRendererComponent(model, renderer), handle_error=False)
    try:
        assert renderer.space_mesh is None
        if backend == "matplotlib":
            assert not renderer.canvas.collections
        else:
            assert rc.find(VegaLite).widget.spec["mark"]["type"] == "point"
    finally:
        rc.close()


def _use_threads_checkbox(rc):
    return rc.find(vw.Checkbox, label="Use Threads").widget


def test_use_threads_is_locked_while_playing():
    """Use Threads can only be changed while the model is not playing."""
    rc = _render_controller(mesa.Model(rng=42))
    try:
        assert not _use_threads_checkbox(rc).disabled

        _button(rc, "▶").click()
        assert _use_threads_checkbox(rc).disabled

        _button(rc, "❚❚").click()
        assert not _use_threads_checkbox(rc).disabled
    finally:
        rc.close()


def test_use_threads_is_unlocked_when_model_stops_itself():
    """A model that stops during a play leaves the checkbox usable."""

    class StoppingModel(mesa.Model):
        def step(self):
            self.stop()

    rc = _render_controller(StoppingModel(rng=42))
    try:
        _button(rc, "▶").click()

        deadline = time.monotonic() + 10
        while _use_threads_checkbox(rc).disabled and time.monotonic() < deadline:
            time.sleep(0.01)

        assert not _use_threads_checkbox(rc).disabled
    finally:
        rc.close()


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
@pytest.mark.parametrize(
    "measure",
    ["Wolves", ["Wolves", "Sheep"], {"Wolves": "red", "Sheep": "blue"}],
)
def test_single_collected_point_is_drawn(backend, measure):
    """A line needs two points, so the first collected values are drawn as dots."""
    model = mesa.Model(rng=42)
    model.datacollector = mesa.DataCollector(
        model_reporters={"Wolves": lambda m: 10, "Sheep": lambda m: 100}
    )

    def has_dots():
        model.datacollector.collect(model)
        plots = []

        def keep(plot):
            plots.append(plot)
            return plot

        component = PLOT_COMPONENTS[backend](model, measure, post_process=keep)
        solara.render(component, handle_error=False)
        if backend == "altair":
            return plots[0].to_dict()["mark"].get("point", False)
        return all(line.get_marker() == "o" for line in plots[0].lines)

    assert has_dots()
    assert not has_dots()


def _collected_model(measures, steps):
    """A model that has collected the given number of rows for each measure."""
    model = mesa.Model(rng=1)
    model.datacollector = mesa.DataCollector(
        model_reporters={name: lambda _: 1 for name in measures}
    )
    for _ in range(steps):
        model.datacollector.collect(model)
    return model


def _space_renderer_with_agents(number):
    """A rendered Altair space holding the given number of agents."""
    model = mesa.Model(rng=1)
    model.grid = OrthogonalMooreGrid((80, 80), random=model.random)
    for cell in list(model.grid)[:number]:
        CellAgent(model).cell = cell
    renderer = SpaceRenderer(model, backend="altair").setup_agents(
        lambda _: AgentPortrayalStyle()
    )
    renderer.render()
    return model, renderer


@pytest.mark.parametrize(
    ("measures", "steps"),
    [(["A"], 5001), (["A", "B", "C"], 1667)],
    ids=["one-measure", "rows-add-up-over-measures"],
)
def test_altair_plot_over_row_limit_raises_readable_error(measures, steps):
    """A plot over the limit names the fix instead of failing with KeyError: 0."""
    plot, _ = make_plot_component(measures, backend="altair")
    model = _collected_model(measures, steps)

    with (
        alt.data_transformers.enable("default"),
        pytest.raises(alt.MaxRowsError, match="disable_max_rows"),
    ):
        solara.render(plot(model), handle_error=False)


@pytest.mark.parametrize(
    ("measures", "steps", "lifted"),
    [
        (["A"], 5000, False),
        (["A", "B", "C"], 1666, False),
        (["A"], 5001, True),
    ],
    ids=["at-limit", "just-under-with-three-measures", "limit-lifted"],
)
def test_altair_plot_draws_all_rows_when_allowed(measures, steps, lifted):
    """A plot within the limit, or with the limit lifted, draws every row."""
    plot, _ = make_plot_component(measures, backend="altair")
    model = _collected_model(measures, steps)

    with alt.data_transformers.enable("default"):
        if lifted:
            alt.data_transformers.disable_max_rows()
        _, rc = solara.render(plot(model), handle_error=False)
        (chart,) = rc.find(VegaLite).widgets
        rows = next(iter(chart.spec["datasets"].values()))
        rc.close()

    assert len(rows) == len(measures) * steps


def test_altair_plot_checks_the_chart_returned_by_post_process():
    """The limit applies to what is drawn, including data added by post_process."""
    extra = alt.Chart(pd.DataFrame({"Step": range(5001)})).mark_point()
    plot, _ = make_plot_component(
        "A",
        backend="altair",
        post_process=lambda chart: chart + extra.encode(x="Step:Q"),
    )

    with (
        alt.data_transformers.enable("default"),
        pytest.raises(alt.MaxRowsError, match="disable_max_rows"),
    ):
        solara.render(plot(_collected_model(["A"], 2)), handle_error=False)


@pytest.mark.parametrize(
    "post_process",
    [None, lambda chart: alt.hconcat(chart, chart)],
    ids=["fitted-chart", "concat-chart"],
)
def test_space_renderer_component_over_row_limit_raises_readable_error(post_process):
    """Both ways of drawing a space chart report the row limit."""
    with alt.data_transformers.enable("default"):
        model, renderer = _space_renderer_with_agents(5001)
        renderer.post_process = post_process

        with pytest.raises(alt.MaxRowsError, match="disable_max_rows"):
            solara.render(
                SpaceRendererComponent(model, renderer, []), handle_error=False
            )


@pytest.mark.parametrize(
    ("number", "lifted"),
    [(5000, False), (5001, True)],
    ids=["at-limit", "limit-lifted"],
)
def test_space_renderer_component_draws_all_agents_when_allowed(number, lifted):
    """A space within the limit, or with the limit lifted, draws every agent."""
    with alt.data_transformers.enable("default"):
        if lifted:
            alt.data_transformers.disable_max_rows()
        model, renderer = _space_renderer_with_agents(number)
        _, rc = solara.render(
            SpaceRendererComponent(model, renderer, []), handle_error=False
        )
        (chart,) = rc.find(VegaLite).widgets
        rows = max(len(data) for data in chart.spec["datasets"].values())
        rc.close()

    assert rows == number


def test_space_renderer_component_keeps_user_artists():
    """SolaraViz redraws its own artists and keeps the ones the user added."""
    model = mesa.Model(rng=42)
    model.grid = OrthogonalMooreGrid((5, 5), random=model.random)
    agent = CellAgent(model)
    agent.cell = model.grid[1, 1]

    renderer = SpaceRenderer(model).setup_agents(lambda a: AgentPortrayalStyle())
    renderer.post_process = lambda ax: ax.axhline(1)
    renderer.render()
    user_line = renderer.canvas.axvline(2)

    for _ in range(2):
        solara.render(SpaceRendererComponent(model, renderer), handle_error=False)

    assert user_line in renderer.canvas.lines
    # the user's line and one line from post_process, not one per redraw
    assert len(renderer.canvas.lines) == 2


def test_components_view_keeps_state_of_plain_function_component(mocker):
    """Moving a card doesn't reset the state of a component that isn't decorated."""
    grid = mocker.spy(solara, "GridDraggable")
    state = {}

    def Component(model):
        state["value"], state["set_value"] = solara.use_state(0)
        solara.Text(str(state["value"]))

    _, rc = solara.render(
        ComponentsView([(Component, 0)], mesa.Model()), handle_error=False
    )
    state["set_value"](5)

    layout = grid.call_args.kwargs["grid_layout"]
    grid.call_args.kwargs["on_grid_layout"]([{**layout[0], "x": 6}])

    assert grid.call_args.kwargs["grid_layout"][0]["x"] == 6
    assert state["value"] == 5
    rc.close()


def test_components_view_passes_new_model_to_plain_function_component():
    """A reused wrapper draws the model of the latest render, such as after Reset."""
    drawn = []

    def Component(model):
        drawn.append(model)
        solara.Text("component")

    first, second = mesa.Model(), mesa.Model()
    current = solara.reactive(first)

    @solara.component
    def Page():
        ComponentsView([(Component, 0)], current.value)

    _, rc = solara.render(Page(), handle_error=False)
    assert drawn[-1] is first

    current.value = second
    assert drawn[-1] is second
    rc.close()
