"""Shared fixtures for the visualization tests."""

from contextlib import suppress

import matplotlib.pyplot as plt
import pytest
import solara


@pytest.fixture(autouse=True)
def _close_pages(monkeypatch):
    """Close the pages a test renders.

    Pages that stay open redraw on every update in later tests.
    """
    pages = []
    render = solara.render

    def tracked_render(element, *args, **kwargs):
        # Start with an empty page, so there is a page to close if the element raises
        container, page = render(solara.Column(), *args, **kwargs)
        try:
            page.render(element)
        except Exception:
            with suppress(Exception):  # close() raises the render error again
                page.close()
            raise
        pages.append(page)
        return container, page

    monkeypatch.setattr(solara, "render", tracked_render)
    yield
    for page in pages:
        page.close()


@pytest.fixture(autouse=True)
def _close_figures():
    """Close the figures a test leaves open."""
    yield
    plt.close("all")
