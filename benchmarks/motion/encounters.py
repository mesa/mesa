"""Encounters: an infection that needs a brief contact.

People walk around on a torus and turn at random moments. Someone infected infects
everyone who comes within a radius. The rate at which one pair meets is known:
2 * radius * mean relative speed / area, with a mean relative speed of 4 / pi.

- sampled:  ticks, that look who is close after everyone moved
- swept:    ticks, that calculate who came close while everyone moved
- events:   Motion, with an event at the exact time of every meeting
"""

import math
import sys
import time
from multiprocessing import Pool

import numpy as np

from mesa import Agent, Model
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.experimental.locations import ContinuousLocation
from mesa.experimental.motion import Motion
from mesa.time import Priority, Schedule

SIZE, TURN = 50.0, 5.0  # width, mean time between turns
IMAGES = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)]) * SIZE


def time_to_meet(delta, velocity, radius, horizon):
    """Return when points at delta, with relative velocities, come within a radius.

    Looks at the nearest copies on the torus, so the relative distance covered
    within the horizon has to be less than the width of the space minus the radius.
    """
    delta = delta - SIZE * np.round(delta / SIZE)
    d = delta[:, None] + IMAGES
    v = velocity[:, None]
    a = (v * v).sum(-1)
    b = (d * v).sum(-1)
    c = (d * d).sum(-1) - radius**2
    root = b * b - a * c
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where((b < 0) & (root >= 0), c / (-b + np.sqrt(np.maximum(root, 0))),
                     np.inf)  # fmt: skip
    t = np.where(c <= 0, 0.0, t).min(1)
    return np.where(t <= horizon, t, np.inf)


class Person(Agent):
    """Someone who walks around."""

    position = ContinuousLocation("space")
    walk = Motion(position)

    def __init__(self, model, position, infected):
        """Start walking."""
        super().__init__(model)
        self.position, self.infected = position, infected
        self.meeting = self.other = None


class Town(Model):
    """The parts that all versions share."""

    def __init__(self, seed, n=100, radius=0.5, tick=None, swept=False):
        """Create people, one of them infected."""
        super().__init__(rng=seed)
        self._default_schedule.cancel()
        self.radius, self.tick, self.swept = radius, tick, swept
        self.space = ContinuousSpace(
            [[0, SIZE]] * 2, torus=True, random=self.random, n_agents=n
        )
        self.cases = []
        self.people = [
            Person(self, p, i == 0)
            for i, p in enumerate(self.rng.random((n, 2)) * SIZE)
        ]
        self.sick = np.zeros(n, bool)
        self.sick[0] = True
        self.start()

    def infect(self, i):
        """Record a case."""
        self.sick[i] = True
        self.cases.append(self.time)
        if self.sick.all():
            self.stop()

    def directions(self, n):
        """Return random directions."""
        angle = self.rng.uniform(0, 2 * np.pi, n)
        return np.column_stack([np.cos(angle), np.sin(angle)])


# --- begin Ticks
class Ticks(Town):
    """Moves everyone at once, in arrays."""

    def start(self):  # noqa: D102
        self.p = self.space.agent_positions.copy()
        self.v = self.directions(len(self.p))
        self.look(np.zeros_like(self.v))
        self.schedule_recurring(self.advance, Schedule(self.tick, self.tick))

    def advance(self):  # noqa: D102
        before = self.v * self.tick
        self.p = (self.p + before) % SIZE
        self.look(before)
        turning = self.rng.random(len(self.p)) < -math.expm1(-self.tick / TURN)
        self.v[turning] = self.directions(turning.sum())

    def look(self, moved):  # noqa: D102
        while True:  # someone infected in this tick can infect others
            s, w = np.flatnonzero(self.sick), np.flatnonzero(~self.sick)
            d = (self.p[w][:, None] - self.p[s]).reshape(-1, 2)
            d -= SIZE * np.round(d / SIZE)
            if self.swept:  # to the point of the tick where they were closest
                v = (moved[w][:, None] - moved[s]).reshape(-1, 2)
                back = (d * v).sum(1) / np.maximum((v * v).sum(1), 1e-300)
                d -= v * np.clip(back, 0, 1)[:, None]
            close = ((d * d).sum(1) <= self.radius**2).reshape(len(w), len(s)).any(1)
            for i in w[close]:
                self.infect(i)
            if not close.any() or not self.swept:
                return


# --- begin Events
class Events(Town):
    """Plans the next meeting of everyone who is infected."""

    def start(self):  # noqa: D102
        for i, person in enumerate(self.people):
            person.i = i
            person.walk.velocity = self.directions(1)[0]
            self.schedule_event(
                self.turn, after=self.rng.exponential(TURN), function_args=[person]
            )
        self.plan(self.people[0])

    def turn(self, person):  # noqa: D102
        person.walk.velocity = self.directions(1)[0]
        self.schedule_event(
            self.turn, after=self.rng.exponential(TURN), function_args=[person]
        )
        if person.infected:
            self.plan(person)
            return
        # Everyone who planned to meet this person, and everyone who will now
        for other in self.people:
            if other.other is person:
                self.plan(other)
        sick = np.flatnonzero(self.sick)
        t = self.times(person, sick)
        for i, after in zip(sick, t):
            other = self.people[i]
            if other.meeting is None or self.time + after < other.meeting.time:
                self.schedule(other, person, after)

    def times(self, person, others):  # noqa: D102
        p, v = self.space.agent_positions, self.space._paths.velocity
        i = person.i
        return time_to_meet(p[others] - p[i], v[others] - v[i], self.radius, 24)

    def plan(self, person):  # noqa: D102
        well = np.flatnonzero(~self.sick)
        if not len(well):
            return
        t = self.times(person, well)
        found = np.isfinite(t.min())
        self.schedule(person, self.people[well[t.argmin()]] if found else None,
                      t.min() if found else 24)  # fmt: skip

    def schedule(self, person, other, after):  # noqa: D102
        if person.meeting is not None:
            person.meeting.cancel()
        person.other = other
        person.meeting = self.schedule_event(
            self.meet, after=after, priority=Priority.HIGH, function_args=[person]
        )

    def meet(self, person):  # noqa: D102
        other, person.meeting, person.other = person.other, None, None
        if other is not None and not other.infected:
            other.infected = True
            self.infect(other.i)
            self.plan(other)
            for p in self.people:
                if p.other is other:
                    self.plan(p)
        self.plan(person)


# --- end


def lines(cls):
    """Count the lines of code of a version."""
    with open(__file__, encoding="utf-8") as f:
        text = f.read().split(f"# --- begin {cls.__name__}\n")[1].split("# ---")[0]
    return sum(bool(x.strip()) and '"""' not in x for x in text.splitlines())


VERSIONS = {
    "sampled, tick of 1": (Ticks, {"tick": 1.0}),
    "sampled, tick of 0.1": (Ticks, {"tick": 0.1}),
    "swept, tick of 1": (Ticks, {"tick": 1.0, "swept": True}),
    "events": (Events, {}),
}


def run(args):
    """Return the times until 1, half and all people are infected, and seconds."""
    name, seed, radius = args
    cls, options = VERSIONS[name]
    model = cls(seed, radius=radius, **options)
    start = time.perf_counter()
    model.run_until(5000)
    cases = np.pad(model.cases, (99 - len(model.cases), 0))
    return cases[49], cases[98], time.perf_counter() - start


def fastest(seconds, names, rounds=5):
    """Time all versions in turns, so that a slow moment of the computer hits all."""
    best = dict.fromkeys(names, np.inf)
    for _ in range(rounds):
        for name in names:
            best[name] = min(best[name], seconds(name))
    return best


if __name__ == "__main__":
    print({c.__name__: lines(c) for c in (Ticks, Events)}, "lines")
    if sys.argv[1:] == ["time"]:

        def seconds(name):  # noqa: D103
            _, end, seconds = run((name, 1, 0.5))
            return seconds / end

        for name, best in fastest(seconds, VERSIONS, 8).items():
            print(f"{name:21s} {best * 1000:.3f} ms per time unit")
        sys.exit()
    # With n people that mix well, i infected and pair rate k, the next case takes
    # 1 / (k * i * (n - i)) on average.
    seeds = 200
    with Pool(8) as pool:
        for radius in (0.25, 1.0):
            k = 2 * radius * 4 / math.pi / SIZE**2
            theory = sum(1 / (k * i * (100 - i)) for i in range(1, 51))
            print(f"radius {radius}: half infected after {theory:.1f} if well mixed")
            for name in VERSIONS:
                r = np.array(pool.map(run, [(name, s, radius) for s in range(seeds)]))
                m, e = r.mean(0), 1.96 * r.std(0, ddof=1) / seeds**0.5
                print(f"  {name:21s} half {m[0]:6.1f} ± {e[0]:.1f}, all {m[1]:6.1f} ± "
                      f"{e[1]:.1f}")  # fmt: skip
