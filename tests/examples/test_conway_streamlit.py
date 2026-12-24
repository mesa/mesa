"""Tests for the Conway Streamlit example."""

import runpy
import sys

import pytest


@pytest.mark.parametrize("num_ticks", [1, 5])
def test_streamlit_simulation_step_alignment(monkeypatch, mocker, num_ticks):
    """The displayed step and progress match the simulation time."""
    streamlit = mocker.Mock()
    streamlit.slider.side_effect = [num_ticks, 15, 20]
    streamlit.button.return_value = True
    streamlit.columns.return_value = [mocker.Mock() for _ in range(3)]

    monkeypatch.setitem(sys.modules, "streamlit", streamlit)
    mocker.patch("time.sleep")

    namespace = runpy.run_module("mesa.examples.basic.conways_game_of_life.st_app")

    model = namespace["model"]

    assert model.time == num_ticks
    assert streamlit.progress.return_value.progress.call_args.args[0] == 1.0
    assert streamlit.empty.return_value.text.call_args.args[0] == (
        f"Step = {num_ticks}"
    )
