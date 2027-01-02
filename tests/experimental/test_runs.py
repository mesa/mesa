"""Tests for runs, and the text that a viewer reads."""

import json

import pytest

from mesa import Model
from mesa.discrete_space import CellAgent, OrthogonalMooreGrid
from mesa.examples.advanced.wolf_sheep.agents import Sheep
from mesa.examples.advanced.wolf_sheep.model import WolfSheep
from mesa.examples.basic.boltzmann_wealth_model.model import BoltzmannWealth
from mesa.examples.basic.schelling.model import Schelling
from mesa.examples.basic.virus_on_network.model import VirusOnNetwork
from mesa.experimental.runs import Run, create_model, describe


class Walker(CellAgent):
    """Walk around at the speed of the model."""

    @property
    def x(self):
        """The column of the grid."""
        return self.cell.coordinate[0]

    def step(self):
        """Move."""
        for _ in range(self.model.speed):
            self.cell = self.cell.neighborhood.select_random_cell()


class Walk(Model):
    """A model with an attribute and a method to use during a run."""

    def __init__(self, n=5, crash_at=0, rng=None):
        """Create the walkers."""
        super().__init__(rng=rng)
        self.crash_at = crash_at
        self.speed = 1
        self.grid = OrthogonalMooreGrid((9, 9), torus=True, random=self.random)
        for agent in Walker.create_agents(self, n):
            agent.cell = self.grid.all_cells.select_random_cell()

    def step(self):
        """Move all agents."""
        if self.crash_at and self.time >= self.crash_at:
            raise ZeroDivisionError("a bug")
        self.agents.shuffle_do("step")


def watch(model):
    """Track the agents and an attribute."""
    model.states.track_agents(model.agents, "walkers", "x")
    model.states.track_model("model", "speed")


def read(lines):
    """Return the header, the frames and how the run ended, like a viewer does."""
    header, frames, ended = None, [], None
    for line in map(json.loads, lines):
        if "run" in line:
            header = line
        elif "time" in line:
            frames.append(line)
        else:
            ended = line
    return header, frames, ended


@pytest.mark.parametrize(
    ("model", "agent_type", "field"),
    [
        (Schelling, None, "type"),
        (BoltzmannWealth, None, "wealth"),
        (VirusOnNetwork, None, "state"),
        (WolfSheep, Sheep, "energy"),
    ],
)
def test_watching_does_not_change_the_run(model, agent_type, field):
    """A run ends the same with a viewer as without one."""

    def watch(m):
        agents = m.agents_by_type[agent_type] if agent_type else m.agents
        m.states.track_agents(agents, "agents", field)

    run = Run(model, watch=watch)
    assert len(run[10]["agents"]) > 0
    alone = create_model(model, {}, 42)
    alone.run_until(10)
    assert run._model.random.getstate() == alone.random.getstate()
    assert run._model.rng.bit_generator.state == alone.rng.bit_generator.state


def test_text_gives_the_same_frames():
    """The text has every value of the frames."""
    run = Run(Walk, watch=watch)
    header, frames, ended = read(run.to_lines(stop=9))
    assert (header["params"], header["seed"], ended) == ({}, 42, None)
    assert header["parameters"]["n"] == {"default": 5, "type": "int"}
    assert [f["time"] for f in frames] == list(range(9))
    for frame, line in zip(run, frames):
        assert frame["walkers"]["x"].to_pylist() == line["walkers"]["x"]


def test_change_keeps_what_was_before_it():
    """A change at a time is seen at that time, and the frames before it stay."""
    run = Run(Walk, watch=watch)
    changed = run.but(changes=[(4, "speed", 0)])
    x, other = (
        [f["walkers"]["x"].to_pylist() for f, _ in zip(r, range(9))]
        for r in (run, changed)
    )
    assert x[:5] == other[:5]
    assert all(places == other[4] for places in other[4:])
    assert [changed[t]["model"]["speed"][0].as_py() for t in (3, 4)] == [1, 0]
    stopped = run.but(changes=[(4, "stop", None)])
    assert len(list(stopped)) == 5
    assert stopped.ended == "stopped"


def test_error_keeps_the_frames_before_it():
    """A model that fails can still be looked at up to that moment."""
    run = Run(Walk, {"crash_at": 3}, watch=watch)
    _, frames, ended = read(run.to_lines(stop=9))
    assert (len(frames), ended) == (3, {"error": "ZeroDivisionError: a bug"})
    with pytest.raises(IndexError, match="a bug"):
        run[3]


def test_model_at_an_earlier_time():
    """The model of any moment can be made again, without changing the run."""
    run = Run(Walk, watch=watch)
    run[10]
    model = run.model_at(4)
    assert model.time == 4
    assert [a.x for a in model.agents] == run[4]["walkers"]["x"].to_pylist()


def test_describe_scenario():
    """Parameters also come from a scenario."""
    about = describe(Schelling)
    assert about["parameters"]["density"] == {"default": 0.8, "type": "float"}
