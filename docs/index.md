# Mesa: Agent-based modeling in Python

```{image} https://joss.theoj.org/papers/10.21105/joss.07668/status.svg
:target: https://doi.org/10.21105/joss.07668
```

```{image} https://github.com/mesa/mesa/workflows/build/badge.svg
:target: https://github.com/mesa/mesa/actions
```

```{image} https://codecov.io/gh/mesa/mesa/branch/main/graph/badge.svg
:target: https://codecov.io/gh/mesa/mesa
```

```{image} https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json
:target: https://github.com/astral-sh/ruff
```

```{image} https://img.shields.io/badge/chat-Discord-5865F2?logo=discord&logoColor=white
:target: https://discord.gg/UUGJvdtEJu
```

[Mesa] is an Apache2 licensed agent-based modeling (or ABM) framework in Python.

Mesa allows users to quickly create agent-based models using built-in core components (such as spatial grids and agent schedulers) or customized implementations; visualize them using a browser-based interface; and analyze their results using Python's data analysis tools. Mesa's goal is to make simulations accessible to everyone, so humanity can more effectively understand and solve complex problems.

![A screenshot of the Wolf Sheep model in Mesa|100%](images/wolf_sheep.png)
*A visualisation of the Wolf Sheep model build with Mesa. An online demo is [available here](https://py.cafe/app/EwoutH/mesa-solara-basic-examples).*

## Features

- Built-in core modeling components
- Flexible agent and model management through AgentSet
- Browser-based Solara visualization
- Built-in tools for data collection and analysis
- Example model library

## Using Mesa
### Installation Options
To install our latest stable Mesa 3 release, run:

```bash
pip install -U mesa
```
Development of Mesa 4 has started. To install our latest Mesa 4 pre-release, use:
```bash
pip install -U --pre mesa
```
To also install our recommended dependencies:
```bash
pip install -U mesa[rec]
```

The `[rec]` option installs additional recommended dependencies needed for visualization, plotting, and network modeling capabilities.

On a Mac, this command might cause an error stating `zsh: no matches found: mesa[rec]`.
In that case, change the command to `pip install -U "mesa[rec]"`.

If the sidebar or fullscreen mode of a visualization doesn't work in a Jupyter notebook, install the Vue 2 versions of `ipyvue` and `ipyvuetify`: `pip install -U "ipyvue<3" "ipyvuetify<3"`. Solara doesn't fully support their Vue 3 versions yet ([solara#1293](https://github.com/widgetti/solara/pull/1293)).

Furthermore, if you are using `nix`, Mesa comes with a flake with devShells and a runnable app:

```bash
nix run github:project-mesa/mesa # for default Python shell
```

For development shell, clone the repository and run the following command from
repository root:

```bash
nix develop .#uv2nix # pure shell
```

### Resources

For help getting started with Mesa, check out these resources:

- [Getting started] - Learn about Mesa's core concepts and components
- [Migration Guide] - Upgrade to Mesa 3.0
- [Mesa Examples] - Browse user-contributed models and implementations
- [Mesa releases] - Check what's new in the latest Mesa version
- [Mesa Extensions] - Overview of mesa's Extensions
- [GitHub Discussions] - Ask questions and discuss Mesa
- [Discord] - Real-time chat with the Mesa community

### Development and Support

Mesa is an open source project and welcomes contributions:

- [GitHub Repository] - Access the source code
- [Issue Tracker] - Report bugs or suggest features
- [Contributors Guide] - Learn how to contribute
- [Developer Guide] - How we work: design principles, standards, review and past decisions
- [GSoC at Mesa — Candidates Guide] - For candidates interested in participating in the Google Summer of Code at Mesa

### Citing Mesa

To cite Mesa in your publication, you can refer to our peer-reviewed article in the Journal of Open Source Software (JOSS):
- ter Hoeven, E., Kwakkel, J., Hess, V., Pike, T., Wang, B., rht, & Kazil, J. (2025). Mesa 3: Agent-based modeling with Python in 2025. Journal of Open Source Software, 10(107), 7668. https://doi.org/10.21105/joss.07668

Our [CITATION.cff](https://github.com/mesa/mesa/blob/main/CITATION.cff) can be used to generate APA, BibTeX and other citation formats.

The original Mesa conference paper from 2015 is [available here](http://conference.scipy.org.s3-website-us-east-1.amazonaws.com/proceedings/scipy2015/jacqueline_kazil.html).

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

[contributors guide]: https://github.com/mesa/mesa/blob/main/CONTRIBUTING.md
[developer guide]: development/index
[GSoC at Mesa — Candidates Guide]: GSoC.md
[github repository]: https://github.com/mesa/mesa/
[github discussions]: https://github.com/mesa/mesa/discussions
[Mesa releases]: https://github.com/mesa/mesa/releases
[issue tracker]: https://github.com/mesa/mesa/issues
[discord]: https://discord.gg/UUGJvdtEJu
[mesa]: https://github.com/mesa/mesa/
[mesa overview]: overview
[mesa examples]: https://mesa.readthedocs.io/stable/examples.html
[migration guide]: migration_guide
[Getting started]: getting_started
[Mesa Extensions]: mesa_extension.md
