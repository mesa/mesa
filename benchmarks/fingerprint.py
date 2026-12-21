"""Fingerprint the seeded results of every core example.

Each example runs a fixed number of steps with a fixed seed, and a short hash is
taken of what it produced. The benchmark workflow runs this on main and on a pull
request, on the same machine, and reports the examples whose results differ.

    python fingerprint.py fingerprints_pr.json --compare fingerprints_main.json
"""

import argparse
import enum
import hashlib
import importlib
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np

# making sure we use this version of mesa and not one
# also installed in site_packages or so.
sys.path.insert(0, os.path.abspath(".."))

import mesa
from mesa.experimental.scenarios import Scenario

EXAMPLES = [
    "basic.boltzmann_wealth_model",
    "basic.schelling",
    "basic.boid_flockers",
    "basic.conways_game_of_life",
    "basic.virus_on_network",
    "advanced.wolf_sheep",
    "advanced.sugarscape_g1mt",
    "advanced.epstein_civil_violence",
    "advanced.pd_grid",
    "advanced.alliance_formation",
    "experimental.tram_model",
]
STEPS = 30
SEED = 42


def build(example):
    """Create the example's model, with its scenario class if it has one."""
    module = importlib.import_module(f"mesa.examples.{example}.model")
    classes = [
        c
        for c in vars(module).values()
        if inspect.isclass(c) and c.__module__ == module.__name__
    ]
    model_class = next(c for c in classes if issubclass(c, mesa.Model))
    scenarios = [c for c in classes if issubclass(c, Scenario)]
    if scenarios:
        return model_class(scenario=scenarios[0](rng=SEED))
    return model_class(rng=SEED)


def agent_state(agent):
    """The agent's own values that a model's behaviour shows in, in a fixed order.

    Numbers (NumPy scalars by their value), strings, tuples, arrays and Enum
    members, plus where the agent is: its cell's coordinate or its position.
    """
    for name, value in sorted(vars(agent).items()):
        if isinstance(value, enum.Enum):
            yield name, (type(value).__name__, value.name)
        elif isinstance(value, np.generic):
            yield name, value.item()
        elif isinstance(value, np.ndarray):
            yield name, value.tobytes()
        elif isinstance(value, bool | int | float | str | tuple):
            yield name, value
    cell = getattr(agent, "cell", None)
    if cell is not None:
        yield "cell", cell.coordinate
    position = getattr(agent, "position", None)
    if position is not None:
        yield "position", np.asarray(position).tobytes()


def digest(model):
    """Hash of the model's current state and the data it has collected."""
    hasher = hashlib.sha256()
    hasher.update(repr((model.time, len(model.agents))).encode())
    hasher.update(repr(model.random.getstate()).encode())
    hasher.update(repr(model.rng.bit_generator.state).encode())
    for agent in sorted(model.agents, key=lambda a: a.unique_id):
        hasher.update(repr((agent.unique_id, list(agent_state(agent)))).encode())
    datacollector = getattr(model, "datacollector", None)
    if datacollector is not None:
        hasher.update(datacollector.get_model_vars_dataframe().to_csv().encode())
        hasher.update(repr(datacollector._agent_records).encode())
        hasher.update(repr(datacollector._agenttype_records).encode())
    return hasher.hexdigest()[:12]


def fingerprint(example):
    """Hash of the example's results after STEPS steps."""
    model = build(example)
    for _ in range(STEPS):
        if not model.running:
            break
        model.step()
    return digest(model)


def compare(current, base_file):
    """Describe which examples' results differ from those in base_file."""
    if not Path(base_file).exists():
        return "No example fingerprints from main to compare with."
    base = json.loads(Path(base_file).read_text())
    names = list(current) + [name for name in base if name not in current]
    changed = [name for name in names if current.get(name) != base.get(name)]
    header = f"Seeded results of the examples ({STEPS} steps, rng={SEED}): "
    if not changed:
        return header + "none changed."
    return header + "changed for " + ", ".join(f"`{name}`" for name in changed) + "."


def main():
    """Fingerprint all examples, save them, and compare if asked."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", help="JSON file to write the fingerprints to")
    parser.add_argument("--compare", help="JSON file with fingerprints to compare to")
    args = parser.parse_args()

    current = {example: fingerprint(example) for example in EXAMPLES}
    Path(args.output).write_text(json.dumps(current, indent=2))
    if args.compare:
        print("\n" + compare(current, args.compare))


if __name__ == "__main__":
    main()
