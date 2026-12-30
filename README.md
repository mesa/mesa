# Mesa: Agent-based modeling in Python

[![PyPI](https://img.shields.io/pypi/v/mesa.svg)](https://pypi.org/project/mesa/) [![Build](https://github.com/mesa/mesa/actions/workflows/build_lint.yml/badge.svg)](https://github.com/mesa/mesa/actions/workflows/build_lint.yml) [![Discord](https://img.shields.io/badge/chat-Discord-5865F2?logo=discord&logoColor=white)](https://discord.gg/UUGJvdtEJu) [![DOI](https://joss.theoj.org/papers/10.21105/joss.07668/status.svg)](https://doi.org/10.21105/joss.07668)

Mesa is an open-source Python library for agent-based modeling (ABM): simulating how the actions and interactions of individual agents, such as people, animals or companies, shape a complex system. Build models from modular core components like spatial grids, agent activation and event scheduling, or your own implementations, visualize them in your browser, and analyze the results with Python's data analysis tools.

If you know NetLogo, Repast or MASON: Mesa is for the same kind of models, written in Python.

[Online demo](https://mesa.readthedocs.io/latest/demo/) · [Getting started](https://mesa.readthedocs.io/stable/getting_started.html) · [Examples](https://mesa.readthedocs.io/stable/examples.html) · [Documentation](https://mesa.readthedocs.io/stable/) · [Discussions](https://github.com/mesa/mesa/discussions) · [Discord](https://discord.gg/UUGJvdtEJu)

![The Wolf-Sheep model running in the browser, with controls, the meadow and a population plot](https://raw.githubusercontent.com/mesa/mesa/main/docs/images/wolf_sheep.png)

## Try it

Play with five example models in the [online demo](https://mesa.readthedocs.io/latest/demo/), without installing anything. Or run one yourself:

```bash
pip install -U "mesa[rec]"
solara run mesa.examples.advanced.wolf_sheep.app
```

This opens the Wolf-Sheep model in your browser. To make your own, follow the [first model tutorial](https://mesa.readthedocs.io/stable/tutorials/0_first_model.html).

You need Python 3.12 or newer. On an older version, pip installs an older Mesa, and the example below won't run. `[rec]` adds the recommended dependencies for visualization and networks; `pip install -U mesa` installs only the core.

## What a model looks like

Agents and models are Python classes. This is a compact Wolf-Sheep model: sheep eat grass, wolves eat sheep, and both need energy to survive.

```python
import mesa
import numpy as np
from mesa.discrete_space import CellAgent, OrthogonalMooreGrid


class Animal(CellAgent):
    def __init__(self, model, cell, energy=10):
        super().__init__(model)
        self.cell = cell
        self.energy = energy

    def step(self):
        self.cell = self.cell.neighborhood.select_random_cell()
        self.energy += self.eat() - 1
        if self.energy < 0:
            self.remove()
        elif self.random.random() < self.birth_rate:
            self.energy /= 2  # shared with the newborn
            type(self)(self.model, self.cell, self.energy)


class Sheep(Animal):
    birth_rate = 0.04

    def eat(self):
        grass = self.model.grass[self.cell.coordinate]
        self.model.grass[self.cell.coordinate] = 0
        return 4 * grass


class Wolf(Animal):
    birth_rate = 0.05

    def eat(self):
        sheep = [a for a in self.cell.agents if isinstance(a, Sheep)]
        if not sheep:
            return 0
        self.random.choice(sheep).remove()
        return 20


class WolfSheep(mesa.Model):
    def __init__(self, rng=None):
        super().__init__(rng=rng)
        self.grid = OrthogonalMooreGrid((40, 40), torus=True, random=self.random)
        self.grass = np.ones((40, 40))
        for species, number in [(Sheep, 200), (Wolf, 40)]:
            for _ in range(number):
                species(self, self.grid.all_cells.select_random_cell())

    def step(self):
        self.grass = np.minimum(self.grass + 1 / 30, 1)  # regrows in 30 steps
        self.agents_by_type[Sheep].shuffle_do("step")
        self.agents_by_type[Wolf].shuffle_do("step")


model = WolfSheep(rng=42)
for _ in range(6):
    model.run_for(25)
    sheep, wolves = (len(model.agents_by_type[s]) for s in (Sheep, Wolf))
    print(f"{model.time:.0f}: {sheep} sheep, {wolves} wolves")
```

No rule describes the population as a whole, but the wolves follow the sheep: more sheep feed more wolves, until there are too few sheep left and the wolves starve. Then the sheep can recover.

## Features

- **Agent management:** select, group and activate agents in any order with `AgentSet`.
- **Spaces:** square and hexagonal grids, networks, Voronoi cells and continuous space (experimental).
- **Time and event scheduling:** regular steps, discrete events, or both in one model.
- **Browser-based visualization:** interactive dashboards in your browser or Jupyter, written in Python.
- **Data collection:** results as pandas DataFrames, ready for analysis.
- **Experiments:** run a model for many parameter settings and seeds, on several cores if you want (experimental in Mesa 4).
- **Reproducible runs:** the same seed and Mesa version give the same results.
- **Example library:** classic models ship with Mesa, and [mesa-examples](https://github.com/mesa/mesa-examples) has many more from the community.

Extensions: [Mesa-Geo](https://github.com/mesa/mesa-geo) for GIS data and [Mesa-LLM](https://github.com/mesa/mesa-llm) for agents that use language models. Both currently require Mesa 3.

## Development

Mesa 3 is the stable version. Mesa 4 is being developed on the `main` branch, so the code here can differ from the version you installed.

| Looking for | Go to |
|---|---|
| What changed in each version | [Releases](https://github.com/mesa/mesa/releases) and the [migration guide](https://mesa.readthedocs.io/latest/migration_guide.html) |
| Progress on Mesa 4 | [Tracking issue](https://github.com/mesa/mesa/issues/3132) |
| Trying Mesa 4 | `pip install -U "mesa[rec]>=4.0.0a0"` and the [development docs](https://mesa.readthedocs.io/latest/) |
| Reporting a bug | [Issues](https://github.com/mesa/mesa/issues) |
| Questions, ideas and design discussions | [Discussions](https://github.com/mesa/mesa/discussions) |
| Development setup and submitting a change | [Contributing guide](https://github.com/mesa/mesa/blob/main/CONTRIBUTING.md) |
| Design principles, standards and past decisions | [Developer guide](https://mesa.readthedocs.io/latest/development/) |

Want to contribute? The best way to start is to [build a model](https://github.com/mesa/mesa/blob/main/CONTRIBUTING.md#start-with-a-model) of a problem you care about. For new features, let's agree on the problem and the design before you write the code.

## Citing Mesa

If you use Mesa in your research, please cite our article in the Journal of Open Source Software:

> ter Hoeven, E., Kwakkel, J., Hess, V., Pike, T., Wang, B., rht, & Kazil, J. (2025). Mesa 3: Agent-based modeling with Python in 2025. *Journal of Open Source Software*, 10(107), 7668. https://doi.org/10.21105/joss.07668

Our [CITATION.cff](https://github.com/mesa/mesa/blob/main/CITATION.cff) can be used to generate APA, BibTeX and other formats.

Mesa is available under the [Apache 2.0 license](https://github.com/mesa/mesa/blob/main/LICENSE).
