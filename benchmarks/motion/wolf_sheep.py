"""Wolf-sheep: a grass patch that follows an animal that keeps walking.

The animals of the example walk 1 in a step, then eat what is in their cell. Here they
keep walking, change their heading every step, and an event moves them at each border.
"""

import math
import sys
import time
from multiprocessing import Pool

import numpy as np

from mesa.examples.advanced.wolf_sheep import model as example
from mesa.examples.advanced.wolf_sheep.agents import Animal, Sheep, Wolf
from mesa.experimental.locations import CellLocation, ContinuousLocation
from mesa.experimental.motion import AgentMotion, Motion


class Walking(Animal):
    """Changes heading where the example takes a step."""

    position = ContinuousLocation("meadow")
    cell = CellLocation("grid", follows=position)
    walk = Motion(position)

    def __init__(self, *args, **kwargs):
        """Start walking right away."""
        super().__init__(*args, **kwargs)
        self.move()

    def move(self):
        """Turn a little. The move itself has already happened."""
        self.heading += math.radians(
            self.random.randrange(50) - self.random.randrange(50)
        )
        self.walk.velocity = (math.cos(self.heading), math.sin(self.heading))


class WalkingSheep(Walking, Sheep):
    """A sheep that keeps walking."""


class WalkingWolf(Walking, Wolf):
    """A wolf that keeps walking."""


crossings = []
cross = AgentMotion._cross


def counted(self, due):
    """Count border crossings."""
    crossings.append(1)
    cross(self, due)


AgentMotion._cross = counted


def run(args):
    """Return the average number of sheep and wolves, seconds, and animal steps."""
    moving, seed = args
    example.Sheep, example.Wolf = (
        (WalkingSheep, WalkingWolf) if moving else (Sheep, Wolf)
    )
    # agents_by_type is by exact class, and the example uses these names
    model = example.WolfSheep(example.WolfSheepScenario(rng=seed))
    herd, seconds, changed, animals = [], 0.0, 0, 0
    crossings.clear()
    for _ in range(200):
        cells = {a: a.cell for a in model.agents if isinstance(a, Animal)}
        start = time.perf_counter()
        model.run_for(1)
        seconds += time.perf_counter() - start
        herd.append([len(model.agents_by_type.get(c, ())) for c in
                     (example.Sheep, example.Wolf)])  # fmt: skip
        alive = [a for a in cells if not a._removed]
        animals += len(alive)
        changed += sum(a.cell is not cells[a] for a in alive)
    return *np.mean(herd[50:], 0), seconds, animals, changed, len(crossings)


def fastest(seconds, names, rounds=5):
    """Time all versions in turns, so that a slow moment of the computer hits all."""
    best = dict.fromkeys(names, np.inf)
    for _ in range(rounds):
        for name in names:
            best[name] = min(best[name], seconds(name))
    return best


if __name__ == "__main__":
    if sys.argv[1:] == ["time"]:

        def seconds(moving):  # noqa: D103
            r = run((moving, 1))
            return r[2] / r[3]

        for moving, best in fastest(seconds, (False, True)).items():
            print(f"{'Motion' if moving else 'today ':6s} "
                  f"{best * 1e6:.1f} µs per animal and step, grass included")  # fmt: skip
        sys.exit()
    seeds = 60
    with Pool(8) as pool:
        for moving in (False, True):
            r = np.array(pool.map(run, [(moving, s) for s in range(seeds)]))
            m, e = r.mean(0), 1.96 * r.std(0, ddof=1) / seeds**0.5
            print(f"{'Motion' if moving else 'today ':6s} sheep {m[0]:.1f} ± {e[0]:.1f}, "
                  f"wolves {m[1]:.1f} ± {e[1]:.1f}; {m[4] / m[3]:.2f} new cells seen and "
                  f"{m[5] / m[3]:.2f} borders crossed per animal and step")  # fmt: skip
