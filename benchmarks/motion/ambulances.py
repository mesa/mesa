"""Ambulances: long drives, rare decisions, and calls at any time.

Someone calls at a random time and place. The nearest free ambulance goes there, also
if it is on its way back to its station. So a call needs all positions right then.

- Ticking:  every ambulance moves a bit in every tick
- ByHand:   events, with the positions between them calculated in the model
- Moving:   events and Motion
"""

import sys
import time
from multiprocessing import Pool

import numpy as np

from mesa import Agent, Model
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.experimental.locations import ContinuousLocation
from mesa.experimental.motion import Motion
from mesa.time import Schedule

SIZE, SPEED = 60.0, 1.0  # km, km per minute


class Region(Model):
    """A square region with stations, ambulances and calls."""

    def __init__(self, cls, seed, n=20, days=2, tick=None, load=0.35):
        """Draw all calls first, so that every version gets the same ones."""
        super().__init__(rng=seed)
        self.space = ContinuousSpace([[0, SIZE]] * 2, random=self.random, n_agents=n)
        self._default_schedule.cancel()
        self.responses, self.waiting, self.tick = [], [], tick
        stations = self.rng.random((n, 2)) * SIZE
        self.fleet = [cls(self, s) for s in stations]
        t, end = 0.0, days * 1440
        self.calls = []
        while (t := t + self.rng.exponential(60 / (load * n))) < end:
            self.calls.append((t, self.rng.random(2) * SIZE, self.rng.exponential(30)))
        if tick is None:
            for call in self.calls:
                self.schedule_event(self.receive, at=call[0], function_args=[call])
        else:
            self.calls.reverse()
            self.schedule_recurring(self.advance, Schedule(interval=tick, start=tick))

    def receive(self, call):
        """Send the nearest free ambulance, or let the call wait."""
        free = [a for a in self.fleet if a.free]
        if not free:
            self.waiting.append(call)
            return
        if isinstance(free[0], ByHand):  # the space doesn't know where these are
            distances = [np.hypot(*(a.position - call[1])) for a in free]
        else:
            distances, _ = self.space.calculate_distances(call[1], free)
        free[int(np.argmin(distances))].respond(call)

    def advance(self):
        """Do one tick: first everyone moves, then the calls since the last tick."""
        for a in self.fleet:
            a.step()
        while self.calls and self.calls[-1][0] <= self.time:
            self.receive(self.calls.pop())


class Ambulance(Agent):
    """What all versions share: help, then take the next call or go back."""

    position = ContinuousLocation("space")

    def __init__(self, model, station):
        """Start at the station."""
        super().__init__(model)
        self.position = self.station = station
        self.free, self.call = True, None

    def respond(self, call):
        """Drive to a call."""
        self.free, self.call = False, call
        self.drive(call[1], self.arrive)

    def arrive(self):
        """Help for a while."""
        self.model.responses.append((self.call[0], self.model.time - self.call[0]))
        self.model.schedule_event(self.leave, after=self.call[2])

    def leave(self):
        """Take a call that waits, or go back to the station."""
        self.free = True
        if self.model.waiting:
            self.respond(self.model.waiting.pop(0))
        else:
            self.drive(self.station, None)


# --- begin Ticking
class Ticking(Ambulance):
    """Moves a bit in every tick."""

    target = then = None

    def drive(self, target, then):  # noqa: D102
        self.target, self.then = target, then

    def step(self):  # noqa: D102
        if self.target is None:
            return
        delta = self.target - self.position
        distance = np.hypot(*delta)
        reach = SPEED * self.model.tick
        if distance > reach:
            self.position += delta / distance * reach
            return
        self.position, self.target = self.target, None
        if self.then is not None:
            self.then()


# --- begin ByHand
class ByHand(Ambulance):
    """Calculates where it is, from where and when it left."""

    trip = event = None

    @property
    def position(self):  # noqa: D102
        if self.trip is None:
            return self.place
        origin, target, start, end = self.trip
        return origin + (target - origin) * ((self.model.time - start) / (end - start))

    @position.setter
    def position(self, place):
        self.place = place

    def drive(self, target, then):  # noqa: D102
        if self.event is not None:
            self.event.cancel()
        origin, now = self.position, self.model.time
        duration = np.hypot(*(target - origin)) / SPEED
        self.trip = (origin, target, now, now + duration) if duration else None
        self.event = self.model.schedule_event(
            self.finish, after=duration, function_args=[target, then]
        )

    def finish(self, target, then):  # noqa: D102
        self.place, self.trip, self.event = target, None, None
        if then is not None:
            then()


# --- begin Moving
class Moving(Ambulance):
    """Uses Motion."""

    position = ContinuousLocation("space")
    motion = Motion(position)

    def drive(self, target, then):  # noqa: D102
        self.motion.go_to(target, SPEED, then)


# --- end


def lines(cls):
    """Count the lines of code of a version."""
    with open(__file__, encoding="utf-8") as f:
        text = f.read().split(f"# --- begin {cls.__name__}\n")[1].split("# ---")[0]
    return sum(bool(x.strip()) and '"""' not in x for x in text.splitlines())


VERSIONS = {
    "tick of 5": (Ticking, 5.0),
    "tick of 1": (Ticking, 1.0),
    "tick of 0.1": (Ticking, 0.1),
    "events by hand": (ByHand, None),
    "Motion": (Moving, None),
}


def run(args):
    """Return response times by call, and seconds."""
    name, seed, n, days = args
    cls, tick = VERSIONS[name]
    model = Region(cls, seed, n, days, tick)
    start = time.perf_counter()
    model.run_until(days * 1440)
    return dict(model.responses), time.perf_counter() - start


def fastest(seconds, names, rounds=5):
    """Time all versions in turns, so that a slow moment of the computer hits all."""
    best = dict.fromkeys(names, np.inf)
    for _ in range(rounds):
        for name in names:
            best[name] = min(best[name], seconds(name))
    return best


if __name__ == "__main__":
    if sys.argv[1:] == ["time"]:
        for n in (20, 200):
            best = fastest(lambda name, n=n: run((name, 1, n, 0.5))[1], VERSIONS, 3)
            for name, seconds in best.items():
                print(f"{n} ambulances, {name:14s} {seconds * 2000:8.1f} ms per day")
        sys.exit()
    with Pool(8) as pool:
        results = {
            name: [r for r, _ in pool.map(run, [(name, s, 20, 2) for s in range(16)])]
            for name in VERSIONS
        }
    for name, runs in results.items():
        both = [
            (r[t], x[t]) for r, x in zip(runs, results["events by hand"]) for t in r
            if t in x
        ]  # fmt: skip
        a, b = np.array(both).T
        print(
            f"{name:14s} {lines(VERSIONS[name][0]):3d} lines, response {a.mean():.3f} min, "
            f"{np.mean(a - b):+.3f} against exact, |difference| of a call: median "
            f"{np.median(abs(a - b)):.3f}, max {abs(a - b).max():.2g}, over 1 minute: "
            f"{np.mean(abs(a - b) > 1):.1%} of {len(a)}"
        )
