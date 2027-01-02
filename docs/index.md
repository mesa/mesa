# Mesa: Agent-based modeling in Python

Mesa is an open-source Python library for agent-based modeling (ABM): simulating how the actions and interactions of individual agents, such as people, animals or companies, shape a complex system. Build models from modular core components like spatial grids, agent activation and event scheduling, or your own implementations, visualize them in your browser, and analyze the results with Python's data analysis tools.

Our goal is to make simulations accessible to everyone, so humanity can more effectively understand and solve complex problems.

![The Wolf-Sheep model running in the browser, with controls, the meadow and a population plot](images/wolf_sheep.png)

## Where to start

| You want to | Go to |
|---|---|
| Try Mesa without installing it | [Online demo](https://mesa.readthedocs.io/latest/demo/) |
| Build your first model | [First model tutorial](tutorials/0_first_model) |
| Learn Mesa step by step | [Getting started](getting_started) |
| See what Mesa can do | [Overview](overview) |
| Start from an existing model | [Examples](examples), and more in [mesa-examples](https://github.com/mesa/mesa-examples) |
| Look up a class or method | [API documentation](apis/api_main) |
| See what's new in each version | [Releases](https://github.com/mesa/mesa/releases) |
| Upgrade to a new major version | [Migration guide](migration_guide) |
| Use GIS data or scale up | [Mesa extensions](mesa_extension) |
| Ask a question | [GitHub Discussions](https://github.com/mesa/mesa/discussions) or [Discord](https://discord.gg/UUGJvdtEJu) |
| Report a bug | [Issue tracker](https://github.com/mesa/mesa/issues) |
| Contribute to Mesa | [Contributing guide](https://github.com/mesa/mesa/blob/main/CONTRIBUTING.md) and [developer guide](development/index) |

## Installation options

Install the latest stable release with the recommended dependencies for visualization and networks:

```bash
pip install -U "mesa[rec]"
```

Then open an example model in your browser:

```bash
solara run mesa.examples.advanced.wolf_sheep.app
```

Mesa requires Python 3.13 or newer. We recommend the latest Python version: it's usually the fastest, has the clearest error messages, and will be supported by new Mesa releases the longest.

To install only the core, use `pip install -U mesa`. You can also add only `[viz]` or only `[network]`.

To try the latest pre-release, use:

```bash
pip install -U "mesa[rec]>=4.0.0a0"
```

The [stable docs](https://mesa.readthedocs.io/stable/) describe the latest stable release, and the [latest docs](https://mesa.readthedocs.io/latest/) describe the development version.

To try an unreleased change, install a branch from GitHub:

```bash
pip install -U "mesa[rec] @ git+https://github.com/mesa/mesa@main"
```

Replace `mesa/mesa` and `main` to use a fork or another branch.

If the sidebar or fullscreen mode of a visualization doesn't work in a Jupyter notebook, update Solara to 1.66.4 or newer: `pip install -U solara`.

## Citing Mesa

If you use Mesa in your research, please cite our article in the Journal of Open Source Software:

> ter Hoeven, E., Kwakkel, J., Hess, V., Pike, T., Wang, B., rht, & Kazil, J. (2025). Mesa 3: Agent-based modeling with Python in 2025. *Journal of Open Source Software*, 10(107), 7668. https://doi.org/10.21105/joss.07668

Our [CITATION.cff](https://github.com/mesa/mesa/blob/main/CITATION.cff) can be used to generate APA, BibTeX and other formats. The original Mesa conference paper from 2015 is [available here](http://conference.scipy.org.s3-website-us-east-1.amazonaws.com/proceedings/scipy2015/jacqueline_kazil.html).

```{toctree}
:hidden: true
:maxdepth: 7

Getting started <getting_started>
Overview <overview>
Examples <examples>
Migration guide <migration_guide>
API Documentation <apis/api_main>
Developer guide <development/index>

```

# Indices and tables

- {ref}`genindex`
- {ref}`modindex`
- {ref}`search`
