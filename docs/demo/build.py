"""Build the online demo: Mesa's example models as static files that run in the browser.

Usage: python docs/demo/build.py OUTPUT_DIR

Solara normally talks to a Python server over a WebSocket. Here that server runs in a web worker with Pyodide (see page.js, worker.js and server.py), so the demo can be hosted with the docs. It contains the versions of Mesa and Solara that are installed when it's built.
"""

import json
import shutil
import sys
import urllib.request
import zipfile
from importlib.metadata import distribution
from pathlib import Path

import solara
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from solara.server import app, server

import mesa

HERE = Path(__file__).parent
# Use the latest stable version of Pyodide. The packages in "pyc" are precompiled,
# so they load faster than those in "full".
LATEST = "https://data.jsdelivr.com/v1/packages/npm/pyodide/resolved"
with urllib.request.urlopen(LATEST) as response:
    PYODIDE = f"https://cdn.jsdelivr.net/pyodide/v{json.load(response)['version']}/pyc/"
# Web servers, file watchers and debuggers can't run in a browser, see server.py
UNAVAILABLE = {
    "debugpy",
    "psutil",
    "pyzmq",
    "starlette",
    "tornado",
    "uvicorn",
    "watchdog",
    "watchfiles",
    "websockets",
}


def find_packages():
    """Split what Mesa's visualization needs in packages from Pyodide and packages to bundle."""
    with urllib.request.urlopen(PYODIDE + "pyodide-lock.json") as response:
        available = json.load(response)["packages"]

    from_pyodide, bundled = set(), {}
    seen, todo = set(), [Requirement("mesa[rec]")]
    while todo:
        requirement = todo.pop()
        name = canonicalize_name(requirement.name)
        key = (name, frozenset(requirement.extras))
        if key in seen or name in UNAVAILABLE:
            continue
        seen.add(key)
        if name in available:
            from_pyodide.add(name)
            continue

        package = distribution(name)
        if name != "mesa":
            bundled[name] = package
        for text in package.requires or []:
            dependency = Requirement(text)
            if dependency.marker is None or any(
                dependency.marker.evaluate(
                    {"extra": extra, "sys_platform": "emscripten"}
                )
                for extra in ["", *requirement.extras]
            ):
                todo.append(dependency)
    return sorted(from_pyodide), bundled.values()


def build(output: Path):
    """Write the demo to a folder."""
    ignore = shutil.ignore_patterns("*.map")

    static = server.solara_static
    shutil.copytree(static, output / "static", ignore=ignore, dirs_exist_ok=True)
    shutil.copytree(
        static.parent / "assets",
        output / "static/assets",
        ignore=ignore,
        dirs_exist_ok=True,
    )
    for name in server.get_nbextension_names():
        source = server.nbextension_root(name)
        shutil.copytree(
            source,
            output / "jupyter/nbextensions" / source.name,
            ignore=ignore,
            dirs_exist_ok=True,
        )

    from_pyodide, bundled = find_packages()
    with zipfile.ZipFile(output / "python.zip", "w", zipfile.ZIP_DEFLATED) as python:
        for name in ("app.py", "server.py"):
            python.write(HERE / name, name)
        mesa_folder = Path(mesa.__file__).parent
        for file in mesa_folder.rglob("*.*"):
            if "__pycache__" not in file.parts:
                python.write(file, Path("mesa") / file.relative_to(mesa_folder))
        for package in bundled:
            for file in package.files:
                # Skip what is installed outside site-packages, such as scripts
                if ".." not in file.parts and file.suffix not in (".pyc", ".map"):
                    python.write(file.locate(), file)

    for name in ("page.js", "worker.js"):
        shutil.copy(HERE / name, output)
    config = {"pyodide": PYODIDE, "packages": from_pyodide}
    (output / "config.json").write_text(json.dumps(config))

    # Load Solara's frontend from its CDN, instead of via a server
    solara.settings.assets.proxy = False
    app.apps["__default__"] = app.AppScript(str(HERE / "app.py"))
    html = server.read_root("", root_path=".", jupyter_root_path="./jupyter")
    html = html.replace("<head>", '<head><script src="page.js"></script>', 1)
    # Solara looks up the part of the path after its root, which should be nothing
    html = html.replace(
        'solara.rootPath = ".";',
        'solara.rootPath = location.pathname.replace(/\\/$/, "");',
    )
    (output / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
