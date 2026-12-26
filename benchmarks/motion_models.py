"""Exploratory models exercising Motion in pursuit and bounded-bounce workflows."""

from __future__ import annotations

import math
import time

from mesa import Agent, Model
from mesa.discrete_space import OrthogonalMooreGrid
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.experimental.locations import CellLocation, ContinuousLocation
from mesa.experimental.motion import Motion


class Prey(Agent):
    """Wandering prey agent in a toroidal continuous space."""

    position = ContinuousLocation("space")
    motion = Motion(position, speed=0.8)

    def __init__(self, model: Model, position) -> None:
        """Initialize prey at ``position`` with a random heading."""
        super().__init__(model)
        self.position = position
        self.motion.angle = self.random.uniform(0, 2 * math.pi)

    def step(self) -> None:
        """Turn randomly and move forward."""
        self.motion.turn(self.random.uniform(-0.4, 0.4))
        self.motion.forward()


class Predator(Agent):
    """Pursuing predator agent using Motion.face() and forward()."""

    position = ContinuousLocation("space")
    motion = Motion(position, speed=1.2)

    def __init__(
        self, model: Model, position, vision: float = 15.0, capture_radius: float = 1.0
    ) -> None:
        """Initialize predator at ``position``."""
        super().__init__(model)
        self.position = position
        self.vision = vision
        self.capture_radius = capture_radius
        self.motion.angle = self.random.uniform(0, 2 * math.pi)
        self.catches = 0

    def step(self) -> None:
        """Pursue the nearest prey within vision and capture if close enough."""
        neighbors, distances = self.model.space.get_agents_in_radius(
            self.position, radius=self.vision, exclude=self
        )
        prey_pairs = [
            (agent, dist)
            for agent, dist in zip(neighbors, distances)
            if isinstance(agent, Prey)
        ]
        if not prey_pairs:
            self.motion.turn(self.random.uniform(-0.2, 0.2))
            self.motion.forward()
            return

        target, dist = min(prey_pairs, key=lambda pair: pair[1])
        self.motion.face(target)
        self.motion.forward(min(self.motion.speed, float(dist)))
        if dist <= self.capture_radius:
            target.remove()
            self.catches += 1


class PursuitModel(Model):
    """Toroidal predator-prey pursuit model using ContinuousLocation + Motion."""

    def __init__(
        self,
        n_prey: int = 60,
        n_predators: int = 10,
        size: float = 40.0,
        rng: int = 42,
    ) -> None:
        """Create a pursuit model with ``n_prey`` and ``n_predators``."""
        super().__init__(rng=rng)
        self.space = ContinuousSpace(
            [[0.0, size], [0.0, size]], torus=True, random=self.random
        )
        for pos in self.rng.random((n_prey, 2)) * size:
            Prey(self, pos)
        for pos in self.rng.random((n_predators, 2)) * size:
            Predator(self, pos)

    def step(self) -> None:
        """Advance prey then predators."""
        self.agents_by_type[Prey].shuffle_do("step")
        self.agents_by_type[Predator].shuffle_do("step")


class SIRWalker(Agent):
    """Bounded-space agent with velocity reflection and a CellLocation follower."""

    position = ContinuousLocation("space")
    cell = CellLocation("grid", follows=position)
    motion = Motion(position, speed=1.0)

    def __init__(self, model: Model, position, state: str = "S") -> None:
        """Initialize an SIR walker with a random unit heading."""
        super().__init__(model)
        self.position = position
        self.state = state
        self.motion.angle = self.random.uniform(0, 2 * math.pi)

    def move_with_bounce(self) -> None:
        """Step forward, reflecting velocity components when hitting a wall."""
        space = self.model.space
        next_pos = self.position + self.motion.velocity
        if not space.in_bounds(next_pos):
            vx, vy = self.motion.velocity
            xmin, xmax = space.dimensions[0]
            ymin, ymax = space.dimensions[1]
            if next_pos[0] < xmin or next_pos[0] > xmax:
                vx = -vx
            if next_pos[1] < ymin or next_pos[1] > ymax:
                vy = -vy
            self.motion.velocity = [vx, vy]
            next_pos = self.position + self.motion.velocity
            if not space.in_bounds(next_pos):
                return
        self.motion.forward()

    def step(self) -> None:
        """Move and infect susceptible neighbors sharing the same grid cell."""
        self.move_with_bounce()
        if self.state == "I":
            for other in self.cell.agents:
                if (
                    isinstance(other, SIRWalker)
                    and other.state == "S"
                    and self.random.random() < self.model.p_infect
                ):
                    other.state = "I"
            if self.random.random() < self.model.p_recover:
                self.state = "R"


class BoundedSIRModel(Model):
    """Bounded continuous SIR model with CellLocation follower."""

    def __init__(
        self,
        n_agents: int = 80,
        n_infected: int = 5,
        size: float = 20.0,
        p_infect: float = 0.25,
        p_recover: float = 0.05,
        rng: int = 42,
    ) -> None:
        """Create a bounded SIR model."""
        super().__init__(rng=rng)
        self.p_infect = p_infect
        self.p_recover = p_recover
        self.space = ContinuousSpace(
            [[0.0, size], [0.0, size]], torus=False, random=self.random
        )
        grid_n = int(size)
        self.grid = OrthogonalMooreGrid(
            (grid_n, grid_n), cell_size=1.0, torus=False, random=self.random
        )
        positions = self.rng.random((n_agents, 2)) * size
        for idx, pos in enumerate(positions):
            state = "I" if idx < n_infected else "S"
            SIRWalker(self, pos, state=state)

    def step(self) -> None:
        """Advance all SIR walkers by one step."""
        self.agents.shuffle_do("step")


def main() -> None:
    """Run both exploratory Motion models and print summary metrics."""
    t0 = time.perf_counter()
    pursuit = PursuitModel()
    for _ in range(50):
        pursuit.step()
    pursuit_dt = time.perf_counter() - t0
    remaining_prey = len(pursuit.agents_by_type.get(Prey, ()))
    total_catches = sum(p.catches for p in pursuit.agents_by_type[Predator])
    print(
        f"PursuitModel (50 steps): {pursuit_dt:.4f}s | "
        f"prey remaining={remaining_prey}, catches={total_catches}"
    )

    t0 = time.perf_counter()
    sir = BoundedSIRModel()
    for _ in range(50):
        sir.step()
    sir_dt = time.perf_counter() - t0
    counts = {s: sum(1 for a in sir.agents if a.state == s) for s in ("S", "I", "R")}
    print(f"BoundedSIRModel (50 steps): {sir_dt:.4f}s | counts={counts}")


if __name__ == "__main__":
    main()
