"""Tests for the portrayal components in Mesa visualization."""

import re

import pytest

from mesa.visualization.components import AgentPortrayalStyle, PropertyLayerStyle


def test_agent_portrayal_style_defaults():
    """Test default values of AgentPortrayalStyle."""
    style = AgentPortrayalStyle()
    assert style.x is None
    assert style.y is None
    assert style.color == "tab:blue"
    assert style.marker == "o"
    assert style.size == 50
    assert style.zorder == 1
    assert style.alpha == 1.0
    assert style.edgecolors is None
    assert style.linewidths == 1.0


def test_agent_portrayal_style_update_attributes():
    """Test updating attributes of AgentPortrayalStyle."""
    style = AgentPortrayalStyle()
    style.update(("marker", "s"), ("size", 75), ("alpha", 0.7))
    assert style.marker == "s"
    assert style.size == 75
    assert style.alpha == 0.7


def test_agent_portrayal_style_update_non_existent_attribute():
    """Test updating a non-existent attribute raises AttributeError."""
    style = AgentPortrayalStyle()
    with pytest.raises(
        AttributeError,
        match=re.escape("'AgentPortrayalStyle' object has no attribute 'shape'"),
    ):
        style.update(("shape", "triangle"))


def test_agent_portrayal_style_update_with_no_arguments():
    """Test updating AgentPortrayalStyle with no arguments does not change the style."""
    original_style = AgentPortrayalStyle(color="blue")
    updated_style = AgentPortrayalStyle(color="blue")
    updated_style.update()
    assert updated_style.color == original_style.color  # Ensure no change


def test_property_layer_style_default_values_with_colormap():
    """Test default values of PropertyLayerStyle with colormap."""
    style = PropertyLayerStyle(colormap="viridis")
    assert style.colormap == "viridis"
    assert style.color is None
    assert style.alpha == 0.8
    assert style.colorbar is True
    assert style.vmin is None
    assert style.vmax is None


def test_property_layer_style_default_values_with_color():
    """Test default values of PropertyLayerStyle with color."""
    style = PropertyLayerStyle(color="red")
    assert style.colormap is None
    assert style.color == "red"
    assert style.alpha == 0.8
    assert style.colorbar is True
    assert style.vmin is None
    assert style.vmax is None


def test_property_layer_style_post_init_both_color_and_colormap_error():
    """Test error when both color and colormap are specified."""
    with pytest.raises(
        ValueError, match=re.escape("Specify either 'color' or 'colormap', not both.")
    ):
        PropertyLayerStyle(colormap="viridis", color="red")


def test_property_layer_style_post_init_neither_color_nor_colormap_error():
    """Test error when neither color nor colormap is specified."""
    with pytest.raises(
        ValueError, match=re.escape("Specify one of 'color' or 'colormap'")
    ):
        PropertyLayerStyle()


@pytest.mark.parametrize("colors", [{"colormap": "viridis"}, {"color": "blue"}])
def test_property_layer_style_vmin_greater_than_vmax_error(colors):
    """Test error when vmin is greater than vmax, and that equal or open bounds work."""
    with pytest.raises(
        ValueError,
        match=re.escape("vmin (1.0) must be less than or equal to vmax (0.0)"),
    ):
        PropertyLayerStyle(**colors, vmin=1.0, vmax=0.0)

    PropertyLayerStyle(**colors, vmin=0.5, vmax=0.5)
    PropertyLayerStyle(**colors, vmin=1.0)
    PropertyLayerStyle(**colors, vmax=0.0)


def test_agent_portrayal_style_allows_negative_scalar_colors():
    """Negative scalar color values are valid for colormapped data (e.g. centered around 0)."""
    int_style = AgentPortrayalStyle(color=-1)
    float_style = AgentPortrayalStyle(color=-2.5)
    assert int_style.color == -1
    assert float_style.color == -2.5


def test_agent_portrayal_style_negative_size_error():
    """Negative size values continue to raise ValueError."""
    with pytest.raises(
        ValueError, match=re.escape("Size must be a non-negative number")
    ):
        AgentPortrayalStyle(size=-1)
