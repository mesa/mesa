"""Tests for the Boltzmann Streamlit example."""

import runpy
import sys

import pytest

from mesa.examples.basic.boltzmann_wealth_model import model as wealth_model


@pytest.mark.parametrize("num_ticks", [1, 5])
def test_streamlit_simulation_step_alignment(monkeypatch, mocker, num_ticks):
    """The plotted Gini values and progress match the simulation time."""
    streamlit = mocker.Mock()
    streamlit.slider.side_effect = [50, num_ticks, 15, 20]
    streamlit.button.return_value = True

    monkeypatch.setitem(sys.modules, "streamlit", streamlit)
    monkeypatch.setitem(sys.modules, "model", wealth_model)
    mocker.patch("time.sleep")

    namespace = runpy.run_module("mesa.examples.basic.boltzmann_wealth_model.st_app")

    model = namespace["model"]
    plotted = namespace["df_gini"]

    assert model.time == num_ticks
    assert plotted["step"].tolist() == list(range(num_ticks + 1))
    assert plotted["gini"].tolist() == pytest.approx(
        model.datacollector.model_vars["Gini"]
    )
    assert streamlit.progress.return_value.progress.call_args.args[0] == 1.0
    assert streamlit.empty.return_value.text.call_args.args[0] == (
        f"Step = {num_ticks}"
    )
