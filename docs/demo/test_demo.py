"""Test the online demo as a visitor uses it: open it in a browser and play each model."""

import functools
import re
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest
from app import MODELS
from build import build
from playwright.sync_api import expect


@pytest.fixture(scope="module")
def demo_url(tmp_path_factory):
    """Build the demo and serve it from a subfolder, like Read the Docs does."""
    root = tmp_path_factory.mktemp("docs")
    build(root / "latest/demo")
    handler = functools.partial(SimpleHTTPRequestHandler, directory=root)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}/latest/demo/"
        server.shutdown()


def test_play_models(page, demo_url):
    """Each model plays, also if the one before it was still playing, and can be paused."""
    # Pytest shows this output if the test fails
    page.on("console", lambda message: print(message.text))
    page.goto(demo_url)
    play = page.get_by_role("button", name="▶")
    # The first time, the browser downloads Python and its packages
    expect(play).to_be_visible(timeout=180_000)

    for title in MODELS:
        page.get_by_role("button", name=title, exact=True).click()
        expect(page.get_by_text("Time: 0.0")).to_be_visible(timeout=60_000)
        play.click()
        expect(page.get_by_text(re.compile("Time: [3-9]"))).to_be_visible(
            timeout=60_000
        )

    page.get_by_role("button", name="❚❚").click()
    expect(play).to_be_visible()
