"""The old imports from mesa.experimental.mesa_signals still work, with a warning."""

import importlib

import pytest

import mesa.experimental.signals
import mesa.signals
from mesa.experimental import mesa_signals


@pytest.mark.parametrize("module", [mesa.signals, mesa.experimental.signals])
def test_old_import_warns(module):
    """Every name is still there, and the warning says where it is now."""
    for name in module.__all__:
        with pytest.warns(FutureWarning, match=f"Import it from {module.__name__} "):
            assert getattr(mesa_signals, name) is getattr(module, name)


def test_warning_points_to_the_import(tmp_path, monkeypatch):
    """The warning is about the file of the user, so Python shows it."""
    (tmp_path / "old_model.py").write_text(
        "from mesa.experimental.mesa_signals import HasEmitters, Observable, emit\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.warns(FutureWarning) as record:
        importlib.import_module("old_model")
    assert {w.filename for w in record} == {str(tmp_path / "old_model.py")}


def test_unknown_name():
    """A name that never existed gives the usual error."""
    assert not hasattr(mesa_signals, "missing")
