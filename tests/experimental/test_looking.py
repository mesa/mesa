"""Looking at a model must not change what happens in it.

A recorder, a plot or a print only reads values. So a model has to do exactly the same
with and without them. The models here are random, to also cover what nobody thought of.
"""

import random

import pytest

from mesa import Agent, Model
from mesa.experimental.data_collection import Recorder
from mesa.experimental.mesa_signals import HasEmitters, Observable, computed_property
from mesa.time import Schedule

VALUES = ["mood", "age", "anger", "protests", "years_left"]


class Citizen(Agent, HasEmitters):
    """Reacts to changes of the country and of itself."""

    mood = Observable()
    age = Observable()

    @computed_property
    def anger(self):
        """Depends on the country and on the agent."""
        return self.model.tax - self.mood

    @computed_property
    def protests(self):
        """Depends on another computed property."""
        return self.anger > self.model.patience

    @computed_property
    def years_left(self):
        """Depends on time."""
        return 10 - self.model.time - self.age

    def __init__(self, model):
        """Listen to values of the country and of the agent itself."""
        super().__init__(model)
        self.mood = self.random.random()
        self.age = 0
        for name in model.reactions:
            source = model if name in ("tax", "time") else self
            source.observe(name, "changed", self.react)
            getattr(source, name)  # once at the start, see computed_property

    def react(self, signal):
        """Read the value that may have changed, and do what the model chose for it."""
        getattr(signal.owner, signal.name)
        getattr(self, self.model.reactions[signal.name])()

    def march(self):
        """Draw a random number, so that one wrong call changes everything after it."""
        self.model.marched += self.random.random()

    def march_if_angry(self):
        """Read another value that depends on what has just changed."""
        if self.protests:
            self.march()

    def calm_down(self):
        """Change a value while other handlers still have to be called."""
        if self.mood < 0.9:
            self.mood += 0.1

    def grow(self):
        """Change a value that is used together with time."""
        if self.age < self.model.time:
            self.age += 1

    def emigrate(self):
        """Leave while other handlers still have to be called."""
        if self.random.random() < 0.2 and len(self.model.agents) > 3:
            self.remove()


class Country(Model):
    """A model with other reactions and other events for each seed."""

    tax = Observable()

    def __init__(self, seed):
        """Choose how agents react to which values, and what happens how often."""
        super().__init__(rng=seed)
        choose = random.Random(seed)
        reactions = ["march", "march_if_angry", "calm_down", "grow", "emigrate"]
        names = choose.sample(["tax", "time", *VALUES], choose.randint(1, 4))
        self.reactions = {name: choose.choice(reactions) for name in names}
        self.patience = choose.uniform(-0.5, 0.5)
        self.marched = 0
        self.tax = 0.5
        Citizen.create_agents(self, 8)
        for event in (self.change_tax, self.change_mood, self.lose_one, self.gain_one):
            if choose.random() < 0.8:
                interval = choose.choice([0.5, 0.7, 1.0])
                self.schedule_recurring(event, schedule=Schedule(interval=interval))

    def change_tax(self):
        """Change a value that all agents depend on."""
        self.tax = self.random.random()

    def change_mood(self):
        """Change a value of one agent."""
        self.random.choice(self.agents.to_list()).mood = self.random.random()

    def lose_one(self):
        """Remove an agent."""
        if len(self.agents) > 3:
            self.random.choice(self.agents.to_list()).remove()

    def gain_one(self):
        """Add an agent."""
        if len(self.agents) < 12:
            Citizen(self)


def run(seed, look):
    """Run a model for 10 time units and return everything that happened in it."""
    model = Country(seed)
    if look == "recorder":
        citizens = model.states.track_agents(model.agents, "citizens", fields=VALUES)
        model.recorder = Recorder(model)
        model.recorder.record(citizens)
    for time in range(1, 11):
        model.run_until(time)
        if look == "read":
            for agent in model.agents:
                for name in VALUES:
                    getattr(agent, name)
            del agent  # it would stay alive after it was removed
    agents = [(agent.unique_id, agent.mood, agent.age) for agent in model.agents]
    return agents, model.marched, model.random.random()


@pytest.mark.parametrize("look", ["recorder", "read"])
def test_looking_does_not_change_the_model(look):
    """The results are the same if nobody looks."""
    changed = [seed for seed in range(100) if run(seed, look) != run(seed, None)]
    assert not changed, f"{len(changed)} of 100 models changed, with seeds {changed}"
