"""Flocking: is a shared moment to look around all it needs?

Five ways to run the same steering rule of the boids example:

- today:   each boid looks, turns and moves, one after the other
- phases:  first everyone moves, then everyone looks and turns
- staged:  first everyone moves, then everyone looks, then everyone turns
- motion:  boids keep moving, and all look and turn at every whole time
- own:     boids keep moving, and each looks once per unit of time, at its own moment
"""

import sys
import time
from multiprocessing import Pool

import numpy as np

from mesa import Agent
from mesa.examples.basic.boid_flockers import model as example
from mesa.examples.basic.boid_flockers.agents import Boid
from mesa.experimental.locations import ContinuousLocation
from mesa.experimental.motion import Motion
from mesa.time import Schedule


def steer(boid, space, position, neighbors, distances):
    """Return the new direction, with the rule of the example."""
    if not neighbors:
        return boid.direction
    delta = space.calculate_difference_vector(position, agents=neighbors)
    change = (
        delta.sum(axis=0) * boid.cohere_factor
        - delta[distances < boid.separation].sum(axis=0) * boid.separate_factor
        + np.asarray([n.direction for n in neighbors]).sum(axis=0) * boid.match_factor
    )
    direction = boid.direction + change / len(neighbors)
    return direction / np.linalg.norm(direction)


class PhasedBoid(Boid):
    """Moves and decides in separate phases of a tick, with Mesa as it is."""

    def move(self):
        """Move for one tick."""
        self.position += self.direction * self.speed

    def look(self):
        """Choose a direction, without turning yet."""
        found = self.get_neighbors_in_radius(self.vision)
        self.next = steer(self, self.space, self.position, *found)

    def turn(self):
        """Turn to the chosen direction."""
        self.direction = self.next

    def decide(self):
        """Look and turn."""
        self.look()
        self.turn()


class MovingBoid(Agent):
    """Keeps moving, and only decides."""

    position = ContinuousLocation("space")
    flight = Motion(position)

    def __init__(self, model, space, position, speed, direction, vision, separation,
                 cohere, separate, match):  # fmt: skip
        """Place the boid; it moves right away."""
        super().__init__(model)
        self.position, self.speed, self.direction = position, speed, direction.copy()
        self.vision, self.separation = vision, separation
        self.cohere_factor, self.separate_factor = cohere, separate
        self.match_factor = match
        self.flight.velocity = direction * speed

    def decide(self):
        """Look and turn."""
        space, position = self.model.space, self.position
        found = space.get_agents_in_radius(position, self.vision, exclude=self)
        self.direction = steer(self, space, position, *found)
        self.flight.velocity = self.direction * self.speed


def build(kind, seed, n=100):
    """Create a model that runs one of the five ways."""
    example.Boid = {"today": Boid, "motion": MovingBoid, "own": MovingBoid}.get(
        kind, PhasedBoid
    )
    model = example.BoidFlockers(example.BoidsScenario(rng=seed, population_size=n))
    agents = model.agents

    def phases():
        agents.do("move")
        agents.shuffle_do("decide")

    def staged():
        agents.do("move")
        agents.do("look")
        agents.do("turn")

    def decide():
        agents.shuffle_do("decide")

    model.calculate_angles = model.update_average_heading = lambda: None
    if kind == "own":
        model._default_schedule.cancel()
        for boid, phase in zip(list(agents), model.rng.random(n)):
            model.schedule_recurring(boid.decide, Schedule(interval=1, start=phase))
    elif kind != "today":
        model.step = {
            "phases": phases,
            "staged": staged,
            "motion": decide,
        }[kind]
    if kind not in (
        "today",
        "own",
    ):  # the scheduled step was bound when the model was made
        model._default_schedule.cancel()
        model._run = model.step
        model.schedule_recurring(model._run, Schedule(interval=1, start=1))
    return model


def measure(model):
    """Return order of the flock, distance to the nearest, and number of neighbors."""
    directions = np.array([a.direction for a in model.agents])
    p = np.array([a.position for a in model.agents])
    d = np.abs(p[:, None] - p[None])
    d = np.hypot(*np.moveaxis(np.minimum(d, 100 - d), -1, 0))
    np.fill_diagonal(d, np.inf)
    return (
        np.hypot(*directions.mean(0)),
        np.median(d.min(1)),
        (d < 10).sum(1).mean(),
    )


def outcome(args):
    """Run one model and measure it."""
    model = build(*args)
    model.run_for(150)
    return measure(model)


def order_matters(kind, seed):
    """Return the angle between two outcomes of a tick that differ only in the shuffle."""
    results = []
    for shuffle in (1, 2):
        model = build(kind, seed)
        model.run_for(20)
        model.random.seed(shuffle)
        model.run_for(1)
        results.append(np.array([a.direction for a in model.agents]))
    dot = np.clip((results[0] * results[1]).sum(1), -1, 1)
    return np.degrees(np.arccos(dot))


def fastest(seconds, names, rounds=5):
    """Time all versions in turns, so that a slow moment of the computer hits all."""
    best = dict.fromkeys(names, np.inf)
    for _ in range(rounds):
        for name in names:
            best[name] = min(best[name], seconds(name))
    return best


if __name__ == "__main__":
    kinds = ("today", "phases", "staged", "motion", "own")
    if sys.argv[1:] == ["time"]:
        for n in (100, 400):

            def seconds(kind, n=n):  # noqa: D103
                model = build(kind, 1, n)
                start = time.perf_counter()
                model.run_for(20)
                return time.perf_counter() - start

            for kind, best in fastest(seconds, kinds).items():
                print(f"{n} boids, {kind:7s} {best / 20 * 1000:6.1f} ms per time unit")
        sys.exit()
    worst = 0
    for seed in range(5):
        a, b = build("phases", seed), build("motion", seed)
        for _ in range(4):
            a.run_for(25)
            b.run_for(25)
            p, q = ([x.position for x in m.agents] for m in (a, b))
            worst = max(worst, np.abs(np.subtract(p, q)).max())
    print("largest difference in position, phases and motion, 5 x 100 ticks:", worst)
    for kind in kinds[:4]:
        angle = np.concatenate([order_matters(kind, s) for s in range(5)])
        print(f"{kind:7s} another shuffle turns a boid {angle.mean():.2f} degrees more "
              f"or less, 95%: {np.quantile(angle, 0.95):.2f}")  # fmt: skip
    seeds = 40
    with Pool(8) as pool:
        for kind in kinds:
            r = np.array(pool.map(outcome, [(kind, s) for s in range(seeds)]))
            m, e = r.mean(0), 1.96 * r.std(0, ddof=1) / seeds**0.5
            print(f"{kind:7s} order {m[0]:.3f} ± {e[0]:.3f}, nearest {m[1]:.2f} ± "
                  f"{e[1]:.2f}, neighbors {m[2]:.1f} ± {e[2]:.1f}")  # fmt: skip
