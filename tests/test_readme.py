"""Test that the example in the README works."""

import re
from pathlib import Path


def test_readme_example():
    """The wolves and sheep in the README both survive the run."""
    readme = Path(__file__).parents[1] / "README.md"
    code = re.search(r"```python\n(.*?)```", readme.read_text("utf-8"), re.DOTALL)[1]

    namespace = {"__name__": "readme"}
    exec(code, namespace)  # noqa: S102

    assert namespace["model"].time == 150
    assert namespace["sheep"] > 0
    assert namespace["wolves"] > 0
