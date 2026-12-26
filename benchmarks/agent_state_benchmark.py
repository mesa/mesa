"""Benchmark the ways an agent attribute can be stored and read back in bulk.

The same file runs on main and on the branches that change how agent state is
stored, so they can be compared::

    PYTHONPATH=/path/to/checkout python benchmarks/agent_state_benchmark.py

Variants, all on a Boltzmann wealth model:

* ``plain``: a plain attribute and no dataset. The baseline.
* ``pull``: a plain attribute and an ``AgentDataSet``, which reads the
  attribute from every agent when asked for data.
* ``numpy``: the attribute lives in a NumPy array. Depending on the checkout
  a ``NumpyAgentDataSet`` holds the array and patches a property onto the
  agent class (``patched``), or the class declares the attribute with
  ``AgentColumn`` and the array is in the model's table of the class, which is
  read and written through ``model.agent_tables`` (``declared``).

On a checkout that has ``ObservableAgentDataSet`` two more variants run:

* ``signal only``: the attribute is an ``Observable`` and nothing listens.
  This is what making the attribute observable costs by itself.
* ``observable``: the attribute is an ``Observable`` and an
  ``ObservableAgentDataSet`` copies every change into a NumPy array.

Scenarios:

* ``boltzmann``: every agent moves and may give a coin each step, so the
  attribute is read and written all the time. Wealth is read in bulk every
  ``read_every`` steps.
* ``sparse``: 0.5% of the agents trade per step and wealth is read in bulk
  every step, so bulk reads dominate.

Reported is the median time per step over the repetitions, with model
construction left out, and separately the cost of single operations, with
the cost of the timing loop subtracted. An ``Observable`` sends no signal
when it is assigned the value it already has, so for the observable variants
``agent.wealth += 1`` is the row that shows the cost of a change.
"""

from __future__ import annotations

import argparse
import gc
import math
import platform
import statistics
import time
import timeit

import numpy as np

import mesa
from mesa import Agent, Model
from mesa.discrete_space import CellAgent, OrthogonalMooreGrid
from mesa.experimental.data_collection import DataRegistry
from mesa.experimental.mesa_signals import HasEmitters, Observable

try:
    from mesa.experimental.data_collection import AgentColumn
except ImportError:  # a checkout where the dataset patches the agent class
    AgentColumn = None

NUMPY = "declared" if AgentColumn is not None else "patched"
VARIANTS = ["plain", "pull", "numpy"]
if hasattr(DataRegistry, "track_agents_observable"):
    VARIANTS += ["signal only", "observable"]


def gini(wealth: np.ndarray) -> float:
    """Return the Gini coefficient of an array of wealth."""
    x = np.sort(wealth)
    n = len(x)
    total = x.sum()
    if n == 0 or total == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * total))


class MoneyAgent(CellAgent):
    """An agent that walks around and gives coins away."""

    def __init__(self, model, cell):
        """Create the agent in a cell with one coin."""
        super().__init__(model)
        self.cell = cell
        self.wealth = 1

    def step(self):
        """Move to a neighboring cell and maybe give a coin to a cellmate."""
        self.cell = self.cell.neighborhood.select_random_cell()
        if self.wealth > 0:
            cellmates = [a for a in self.cell.agents if a is not self]
            if cellmates:
                other = self.random.choice(cellmates)
                other.wealth += 1
                self.wealth -= 1


if AgentColumn is not None:

    class NumpyMoneyAgent(MoneyAgent):
        """A MoneyAgent whose wealth is declared as a NumPy column."""

        wealth = AgentColumn(int, default=1)

else:

    class NumpyMoneyAgent(MoneyAgent):
        """A MoneyAgent whose wealth the dataset moves into a NumPy array."""


class ObservableMoneyAgent(MoneyAgent, HasEmitters):
    """A MoneyAgent whose wealth sends a signal when it changes."""

    wealth = Observable()


class Boltzmann(Model):
    """A Boltzmann wealth model that stores wealth in one of the variants."""

    def __init__(
        self, n=100, variant="plain", scenario="boltzmann", read_every=1, rng=42
    ):
        """Create the model, its dataset and its agents."""
        super().__init__(rng=rng)
        self.variant = variant
        self.scenario = scenario
        self.read_every = read_every
        side = max(1, round(math.sqrt(n)))
        self.grid = OrthogonalMooreGrid((side, side), random=self.random)
        registry = self.data_registry
        self.state = None
        self.table = None  # the columns of a declared attribute
        agent_class = MoneyAgent
        if variant == "pull":
            self.state = registry.track_agents(self.agents, "wealth", "wealth")
        elif variant == "numpy":
            agent_class = NumpyMoneyAgent
            if AgentColumn is not None:
                self.state = registry.track_agents_numpy(
                    agent_class, "wealth", "wealth"
                )
                self.table = self.agent_tables[agent_class]
            else:
                self.state = registry.track_agents_numpy(
                    agent_class, "wealth", "wealth", n=n, dtype=int
                )
        elif variant in ("signal only", "observable"):
            agent_class = ObservableMoneyAgent
            if variant == "observable":
                self.state = registry.track_agents_observable(
                    agent_class, "wealth", "wealth", n=n, dtype=int
                )
        agent_class.create_agents(
            self, n, self.random.choices(self.grid.all_cells.cells, k=n)
        )
        self.agent_list = list(self.agents)
        self.n_steps = 0
        self.snapshots = []
        self.ginis = []

    def step(self):
        """Advance the model by one step and read wealth when it is due."""
        self.n_steps += 1
        if self.scenario == "sparse":
            agents = self.agent_list
            for _ in range(max(1, len(agents) // 200)):
                giver, taker = self.random.sample(agents, 2)
                if giver.wealth > 0:
                    giver.wealth -= 1
                    taker.wealth += 1
        else:
            self.agents.shuffle_do("step")
        if self.n_steps % self.read_every == 0:
            self.read()

    def read(self):
        """Keep a copy of every agent's wealth and compute the Gini coefficient."""
        if self.state is None:
            wealth = np.fromiter((a.wealth for a in self.agent_list), float)
            self.snapshots.append(wealth)
        elif self.variant == "pull":
            rows = self.state.data
            self.snapshots.append(rows)
            wealth = np.fromiter((row["wealth"] for row in rows), float)
        elif self.variant == "numpy" and AgentColumn is not None:
            wealth = self.table["wealth"]
            self.snapshots.append((self.table.unique_ids, wealth))
        else:
            self.snapshots.append((self.state.agent_ids.copy(), self.state.data_copy))
            wealth = self.snapshots[-1][1][:, 0]
        self.ginis.append(gini(wealth))


def label(variant: str) -> str:
    """Return the variant's name as printed."""
    return f"numpy ({NUMPY})" if variant == "numpy" else variant


def bench_model(scenario, read_every, n, steps, reps):
    """Time the step loop of every variant and print a table."""
    times = {v: [] for v in VARIANTS}
    ginis = {}
    for rep in range(reps):
        # rotate and reverse the order, so no variant always runs first
        order = VARIANTS[rep % len(VARIANTS) :] + VARIANTS[: rep % len(VARIANTS)]
        if rep % 2:
            order = order[::-1]
        for variant in order:
            model = Boltzmann(
                n=n, variant=variant, scenario=scenario, read_every=read_every, rng=rep
            )
            gc.collect()
            start = time.perf_counter()
            for _ in range(steps):
                model.step()
            times[variant].append((time.perf_counter() - start) / steps * 1000)
            ginis.setdefault(rep, {})[variant] = model.ginis[-1]
            model.remove_all_agents()
    # the variants must model the same thing
    for rep, values in ginis.items():
        if len({round(g, 12) for g in values.values()}) != 1:
            raise AssertionError(f"variants disagree in repetition {rep}: {values}")
    base = statistics.median(times["plain"])
    print(f"\n{scenario}, read every {read_every} step(s), {n} agents, {steps} steps")
    print(
        f"{'variant':18s} {'median ms/step':>15s} {'min':>9s} {'max':>9s} {'x plain':>8s}"
    )
    for variant in VARIANTS:
        t = times[variant]
        med = statistics.median(t)
        print(
            f"{label(variant):18s} {med:15.3f} {min(t):9.3f} {max(t):9.3f} {med / base:8.2f}"
        )


def _per_call(stmt, namespace, number, repeat=7):
    """Return the best time per call in nanoseconds, without the timing loop's own cost.

    An empty statement is timed the same way and subtracted. Otherwise the
    loop's cost, which is as large as a plain attribute read, is counted as
    part of every operation.
    """
    best = min(timeit.repeat(stmt, globals=namespace, number=number, repeat=repeat))
    loop = min(timeit.repeat("pass", globals=namespace, number=number, repeat=repeat))
    return (best - loop) / number * 1e9


def bench_single_operations(n=1000):
    """Time one read, one write, creating and removing an agent, and bulk work."""
    print(f"\nsingle operations, {n} agents (best of 7)")
    header = f"{'operation':34s}" + "".join(f"{label(v):>18s}" for v in VARIANTS)
    print(header)
    rows = {
        "read agent.wealth (ns)": [],
        "agent.wealth = 5 (ns)": [],
        "agent.wealth += 1 (ns)": [],
        "create an agent (ns)": [],
        "remove an agent (ns)": [],
        "copy of all wealth (us)": [],
        "add 1 to all wealth (us)": [],
    }
    for variant in VARIANTS:
        model = Boltzmann(n=n, variant=variant)
        agent = model.agent_list[n // 2]
        cell = model.grid.all_cells.cells[0]
        agent_class = type(agent)
        ns = {"agent": agent, "model": model, "cell": cell, "cls": agent_class}
        rows["read agent.wealth (ns)"].append(_per_call("agent.wealth", ns, 200_000))
        rows["agent.wealth = 5 (ns)"].append(_per_call("agent.wealth = 5", ns, 200_000))
        rows["agent.wealth += 1 (ns)"].append(
            _per_call("agent.wealth += 1", ns, 200_000)
        )

        # creation and removal, on a fresh model each time
        created, removed = [], []
        for _ in range(7):
            fresh = Boltzmann(n=n, variant=variant)
            cell = fresh.grid.all_cells.cells[0]
            gc.collect()
            start = time.perf_counter()
            new = [agent_class(fresh, cell) for _ in range(n)]
            created.append((time.perf_counter() - start) / n * 1e9)
            start = time.perf_counter()
            for a in new:
                a.remove()
            removed.append((time.perf_counter() - start) / n * 1e9)
            fresh.remove_all_agents()
        rows["create an agent (ns)"].append(min(created))
        rows["remove an agent (ns)"].append(min(removed))

        # bulk work over all agents
        ns["np"] = np
        ns["agents"] = model.agent_list
        ns["state"] = model.state
        ns["table"] = model.table
        # only a NumPy column can be written as a whole; an observable's array
        # follows the agents, so its values are still changed one agent at a time
        add = "for a in agents: a.wealth += 1"
        if model.state is None:
            copy = "np.fromiter((a.wealth for a in agents), float)"
        elif variant == "pull":
            copy = "state.data"
        elif variant == "observable":
            copy = "state.data_copy"
        elif AgentColumn is not None:
            copy = "table['wealth']"
            add = "table.update(lambda t: {'wealth': t['wealth'] + 1})"
        else:
            copy = "state.data_copy"
            add = "state.data[:, 0] += 1"
        rows["copy of all wealth (us)"].append(_per_call(copy, ns, 200) / 1000)
        rows["add 1 to all wealth (us)"].append(_per_call(add, ns, 200) / 1000)
        model.remove_all_agents()
    for name, values in rows.items():
        print(f"{name:34s}" + "".join(f"{v:18.1f}" for v in values))


def main():
    """Run the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=7, help="repetitions per table")
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[100, 1000, 10000], help="agent counts"
    )
    args = parser.parse_args()
    print(
        f"mesa {mesa.__version__}, NumPy agent state: {NUMPY}, "
        f"Python {platform.python_version()}, numpy {np.__version__}"
    )
    assert issubclass(NumpyMoneyAgent, Agent)
    bench_single_operations()
    for scenario, read_every in (("boltzmann", 1), ("boltzmann", 10), ("sparse", 1)):
        for n in args.sizes:
            if scenario == "sparse":
                steps = 200
            else:
                steps = {100: 200, 1000: 100}.get(n, 20 if n >= 10000 else 50)
            bench_model(scenario, read_every, n, steps, args.reps)


if __name__ == "__main__":
    main()
