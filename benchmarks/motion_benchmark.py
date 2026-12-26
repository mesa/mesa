"""Benchmark and ergonomics comparison for the experimental Motion descriptor."""

from __future__ import annotations

import math
import statistics
import time

import numpy as np

from mesa import Agent, Model
from mesa.discrete_space import OrthogonalVonNeumannGrid
from mesa.examples.advanced.wolf_sheep.agents import GrassPatch
from mesa.examples.advanced.wolf_sheep.model import WolfSheep, WolfSheepScenario
from mesa.examples.basic.boid_flockers.model import BoidFlockers, BoidsScenario
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.experimental.locations import CellLocation, ContinuousLocation
from mesa.experimental.motion import Motion


class MotionBoid(Agent):
    """Boid using ContinuousLocation + Motion instead of ContinuousSpaceAgent."""

    position = ContinuousLocation("space")
    motion = Motion(position)

    def __init__(
        self,
        model,
        position,
        speed=1.0,
        heading=(1.0, 0.0),
        vision=10.0,
        separation=2.0,
        cohere=0.03,
        separate=0.015,
        match=0.05,
    ):
        """Create a Motion-backed boid."""
        super().__init__(model)
        self.position = position
        self.motion.speed = speed
        self.motion.heading = heading
        self.vision = vision
        self.separation = separation
        self.cohere_factor = cohere
        self.separate_factor = separate
        self.match_factor = match
        self.neighbors = []

    def step(self):
        """Steer toward neighbors and advance using Motion."""
        pos = self.position
        neighbors, distances = self.model.space.get_agents_in_radius(
            pos, radius=self.vision, exclude=self
        )
        self.neighbors = neighbors
        if not neighbors:
            self.motion.forward()
            return

        delta = self.model.space.calculate_difference_vector(pos, agents=neighbors)
        cohere_vector = delta.sum(axis=0) * self.cohere_factor
        separation_vector = (
            -1 * delta[distances < self.separation].sum(axis=0) * self.separate_factor
        )
        match_vector = (
            np.asarray([n.motion.heading for n in neighbors]).sum(axis=0)
            * self.match_factor
        )

        self.motion.heading = self.motion.heading + (
            cohere_vector + separation_vector + match_vector
        ) / len(neighbors)
        self.motion.forward()


class MotionBoidFlockers(Model):
    """BoidFlockers variant backed by ContinuousLocation and Motion."""

    def __init__(self, scenario: BoidsScenario = BoidsScenario):
        """Create the Motion-backed BoidFlockers model."""
        super().__init__(scenario=scenario)
        self.space = ContinuousSpace(
            [[0, scenario.width], [0, scenario.height]],
            torus=True,
            random=self.random,
            n_agents=scenario.population_size,
        )
        positions = (
            self.rng.random(size=(scenario.population_size, 2)) * self.space.size
        )
        headings = self.rng.uniform(-1, 1, size=(scenario.population_size, 2))
        headings[~headings.any(axis=1)] = (1, 0)
        MotionBoid.create_agents(
            self,
            scenario.population_size,
            position=positions,
            speed=scenario.speed,
            heading=headings,
            vision=scenario.vision,
            separation=scenario.separation,
            cohere=scenario.cohere,
            separate=scenario.separate,
            match=scenario.match,
        )

    def step(self):
        """Advance all boids by one step."""
        self.agents.shuffle_do("step")


class MotionAnimal(Agent):
    """Wolf-Sheep animal using ContinuousLocation + CellLocation + Motion."""

    position = ContinuousLocation("meadow")
    cell = CellLocation("grid", follows=position)
    motion = Motion(position, speed=1.0)

    def __init__(
        self, model, energy=8, p_reproduce=0.04, energy_from_food=4, position=None
    ):
        """Create a Motion-backed Wolf-Sheep animal."""
        super().__init__(model)
        self.energy = energy
        self.p_reproduce = p_reproduce
        self.energy_from_food = energy_from_food
        self.motion.angle = self.random.uniform(0, 2 * math.pi)
        self.position = position

    def spawn_offspring(self):
        """Spawn an offspring at the parent's position."""
        self.energy /= 2
        self.__class__(
            self.model,
            self.energy,
            self.p_reproduce,
            self.energy_from_food,
            self.position,
        )

    def move(self):
        """Turn randomly and step forward."""
        self.motion.turn(
            math.radians(self.random.randrange(50) - self.random.randrange(50))
        )
        self.motion.forward()

    def feed(self):
        """Feed at the current location."""

    def step(self):
        """Advance the animal by one step."""
        self.move()
        self.energy -= 1
        self.feed()
        if self.energy < 0:
            self.remove()
        elif self.random.random() < self.p_reproduce:
            self.spawn_offspring()


class MotionSheep(MotionAnimal):
    """Sheep agent using Motion."""

    def feed(self):
        """Eat fully grown grass at the current cell if available."""
        grass_patch = next(
            (obj for obj in self.cell.agents if isinstance(obj, GrassPatch)), None
        )
        if grass_patch is not None and grass_patch.fully_grown:
            self.energy += self.energy_from_food
            grass_patch.get_eaten()


class MotionWolf(MotionAnimal):
    """Wolf agent using Motion."""

    def feed(self):
        """Eat a sheep at the current cell if available."""
        sheep = [obj for obj in self.cell.agents if isinstance(obj, MotionSheep)]
        if sheep:
            self.energy += self.energy_from_food
            self.random.choice(sheep).remove()


class MotionWolfSheep(Model):
    """WolfSheep variant using Motion for animal movement."""

    def __init__(self, scenario: WolfSheepScenario = WolfSheepScenario):
        """Create the Motion-backed WolfSheep model."""
        super().__init__(scenario=scenario)
        self.grid = OrthogonalVonNeumannGrid(
            [scenario.width, scenario.height], torus=True, random=self.random
        )
        size = [scenario.width, scenario.height]
        self.meadow = ContinuousSpace(
            [[0, scenario.width], [0, scenario.height]],
            torus=True,
            random=self.random,
        )
        MotionSheep.create_agents(
            self,
            scenario.initial_sheep,
            energy=self.rng.random((scenario.initial_sheep,))
            * 2
            * scenario.sheep_gain_from_food,
            p_reproduce=scenario.sheep_reproduce,
            energy_from_food=scenario.sheep_gain_from_food,
            position=self.rng.random((scenario.initial_sheep, 2)) * size,
        )
        MotionWolf.create_agents(
            self,
            scenario.initial_wolves,
            energy=self.rng.random((scenario.initial_wolves,))
            * 2
            * scenario.wolf_gain_from_food,
            p_reproduce=scenario.wolf_reproduce,
            energy_from_food=scenario.wolf_gain_from_food,
            position=self.rng.random((scenario.initial_wolves, 2)) * size,
        )
        for cell in self.grid:
            fully_grown = self.random.choice([True, False])
            countdown = (
                0
                if fully_grown
                else self.random.randrange(0, scenario.grass_regrowth_time)
            )
            GrassPatch(self, countdown, scenario.grass_regrowth_time, cell)

    def step(self):
        """Advance sheep then wolves."""
        self.agents_by_type[MotionSheep].shuffle_do("step")
        self.agents_by_type[MotionWolf].shuffle_do("step")


def _time_model(factory, steps: int, repeats: int = 5) -> tuple[float, float]:
    # Warmup
    m = factory()
    for _ in range(steps):
        m.step()

    timings = []
    for _ in range(repeats):
        m = factory()
        t0 = time.perf_counter()
        for _ in range(steps):
            m.step()
        timings.append(time.perf_counter() - t0)
    return min(timings), statistics.mean(timings)


def main() -> None:
    """Run BoidFlockers and WolfSheep Motion benchmarks."""
    boids_scenario = BoidsScenario(population_size=100, rng=42)
    ws_scenario = WolfSheepScenario(rng=42)

    b_base = _time_model(lambda: BoidFlockers(boids_scenario), steps=50)
    b_motion = _time_model(lambda: MotionBoidFlockers(boids_scenario), steps=50)

    w_base = _time_model(lambda: WolfSheep(ws_scenario), steps=50)
    w_motion = _time_model(lambda: MotionWolfSheep(ws_scenario), steps=50)

    print("BoidFlockers (100 agents, 50 steps, min/mean of 5 runs):")
    print(
        f"  ContinuousSpaceAgent baseline : min={b_base[0]:.4f}s  mean={b_base[1]:.4f}s"
    )
    print(
        f"  ContinuousLocation + Motion   : min={b_motion[0]:.4f}s  mean={b_motion[1]:.4f}s"
    )
    print(f"  Ratio (Motion / baseline)     : {b_motion[0] / b_base[0]:.2f}x (min)")

    print("\nWolfSheep (50 steps, min/mean of 5 runs):")
    print(
        f"  ContinuousLocation baseline   : min={w_base[0]:.4f}s  mean={w_base[1]:.4f}s"
    )
    print(
        f"  ContinuousLocation + Motion   : min={w_motion[0]:.4f}s  mean={w_motion[1]:.4f}s"
    )
    print(f"  Ratio (Motion / baseline)     : {w_motion[0] / w_base[0]:.2f}x (min)")


if __name__ == "__main__":
    main()
