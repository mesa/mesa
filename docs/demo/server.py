"""Run Solara's server in a web worker, where it can't use sockets, threads or processes."""

import asyncio
import functools
import sys
import types
from importlib.machinery import ModuleSpec

from pyodide.ffi import to_js

# Solara and ipykernel import these, but the demo doesn't use them
UNAVAILABLE = {"debugpy", "psutil", "tornado", "zmq"}


class UnavailableModules:
    """Import the unavailable packages as modules that have an empty class for every name."""

    def find_spec(self, name, path=None, target=None):
        """Handle the unavailable packages and their submodules."""
        if name.split(".")[0] in UNAVAILABLE:
            return ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        """Create a module that makes its classes when they are asked for."""
        module = types.ModuleType(spec.name)
        module.__getattr__ = empty_class
        return module

    def exec_module(self, module):
        """Do nothing, since there is no code to run."""


@functools.cache
def empty_class(name):
    """Return a class that can be subclassed, raised, and asked for any attribute."""
    if name.startswith("__"):
        raise AttributeError(name)
    metaclass = type(
        "Empty", (type,), {"__getattr__": lambda cls, name: empty_class(name)}
    )
    return metaclass(name, (Exception,), {})


sys.meta_path.insert(0, UnavailableModules())

import solara  # noqa: E402
from solara.server import app, kernel_context, server, websocket  # noqa: E402

solara.settings.assets.proxy = False
app.apps["__default__"] = app.AppScript("app.py")
app.apps["__default__"].init()


def connect(kernel_id, page_id, send):
    """Serve the page like Solara does for a WebSocket, and return a function to pass it messages."""
    messages = asyncio.Queue()

    class PageSocket(websocket.WebsocketWrapper):
        def send_text(self, data):
            send(data)

        def send_bytes(self, data):
            send(to_js(memoryview(data)))

        async def receive(self):
            return await messages.get()

        def close(self):
            pass

    kernel_context.async_context_id.set(kernel_id)
    # The queue keeps a reference to this task
    asyncio.ensure_future(  # noqa: RUF006
        server.app_loop(PageSocket(), {}, {}, "demo", kernel_id, page_id)
    )

    def receive(data):
        """Pass a message from the page to the server."""
        messages.put_nowait(data if isinstance(data, str) else data.to_bytes())

    return receive
