"""Shared fixtures for the visualization tests."""

import pytest
import solara


@pytest.fixture(autouse=True)
def _close_pages(monkeypatch):
    """Close the pages a test renders.

    Pages that stay open redraw on every update in later tests.
    """
    pages = []
    render = solara.render

    def tracked_render(*args, **kwargs):
        container, page = render(*args, **kwargs)
        pages.append(page)
        return container, page

    monkeypatch.setattr(solara, "render", tracked_render)
    yield
    for page in pages:
        page.close()
