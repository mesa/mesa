# Contributing

_For candidates interested in participating in the Google Summer of Code (GSoC), check out Mesa’s [GSoC guide](https://github.com/mesa/mesa/blob/main/docs/GSoC.md)._

Welcome! As an open source project, Mesa welcomes contributions of many forms, from beginners and experts alike: code, bug reports, reviews, documentation, tutorials, examples, answering questions, and sharing Mesa with others. We post our development session agendas and notes on [Mesa discussions], and we have a [Discord] for casual conversation.

No contribution is too small. Contributions can be too big, though, so let's talk first.

## Start with a model

Not sure where to start? Build a model. Good features come from people who have a drive to do something that's hard right now.

1. **Model a real problem.** Think about something that's weird in your own city, neighbourhood, community or faculty, and try to model it in Mesa.
2. **When something is hard to model, ask why.** Is the behaviour not clear? Are you missing data? Do you understand the problem? Or is there something you can't do in Mesa?
3. **If it's Mesa, find out if others have the same problem.** Think about use cases, look through papers and other libraries, and check open issues, discussions and PRs. Then join the conversation, or start one.

Most importantly: enjoy building models!

Already ran into something in your own model? Go straight to [how we work](#how-we-work-in-short).

### What to learn along the way

**I'm a modeller, but not an experienced developer.** Awesome! You probably already found things Mesa can't do (elegantly), and that's the hardest part to learn. What's left is the tools: an IDE like [PyCharm](https://www.jetbrains.com/pycharm/) or [VSCode](https://code.visualstudio.com/), and Git and GitHub. That takes some time to click, and [GitHub Desktop](https://desktop.github.com/) helps. For small changes to the docs, [github.dev](https://github.dev/mesa/mesa) is enough.

**I'm a developer, but not a modeller.** Awesome! You know the tools, so now start thinking like a modeller. Follow our [Getting Started](https://mesa.readthedocs.io/latest/getting_started.html) tutorials and dive into the source code as you go. Play with the [examples](https://github.com/mesa/mesa-examples) and modify them. If you can, take a course on [ABM concepts](https://ocw.tudelft.nl/course-lectures/agent-based-modeling/) or [ABM with Mesa](https://www.complexityexplorer.org/courses/172-agent-based-models-with-python-an-introduction-to-mesa). The code in them might be a bit outdated, but the concepts are sound.

**I'm both.** That's great! Model something ambitious, and tell us where Mesa holds you back. Start small, but don't be afraid to dream big!

**I'm neither.** Start with the tutorials and build models for fun. The rest comes with experience.

## How we work, in short

Most of the work in improving Mesa is agreeing on **what problem we are solving, for whom**, and **what a good solution looks like**. Code comes after that. So:

- **Bug fixes**: for clear, scoped bugs, open a PR directly. Include a minimal reproducer. For larger or unclear bugs, open an issue first.
- **Enhancements and new features**: open an [issue](https://github.com/mesa/mesa/issues) or [discussion](https://github.com/mesa/mesa/discussions) first, and wait for a maintainer to agree on direction before opening a PR.
- **Questions and ideas**: start a [discussion](https://github.com/mesa/mesa/discussions).

It's always easier to move from a discussion to an implementation than to rework a large PR. The [developer guide](https://mesa.readthedocs.io/latest/development/) explains this process in more depth, along with our design principles, standards, and past decisions.

## Our side of it

Mesa is run entirely by volunteers. Most of us have full-time day jobs and maintain Mesa in our free time. Writing code has become a lot faster, but reviewing it hasn't: for every PR we need to understand the problem, think through the design, and maintain the result for years. So a reply can take a while, and sometimes we say no to code that works. Please don't ping maintainers to speed things up.

What helps us most is a clear problem from a real model, a small PR that you understand yourself, and [reviewing or testing](https://mesa.readthedocs.io/latest/development/review.html#peer-review-by-contributors) someone else's.

> [!IMPORTANT]
> **Right now (December 2026):** we're getting far more PRs than we can review with the care they deserve. For now, contributors without write access can have **one open PR at a time**, including drafts, until they have 25 merged PRs. If someone is already working on an issue, ask them before opening a PR for it. See [#5319](https://github.com/mesa/mesa/issues/5319) for the details and the latest status.

## Setting up and submitting a change

1. Fork the Mesa repository and [clone your repository] to your machine.
2. Create a branch: `git checkout -b BRANCH_NAME`, and run `git config pull.rebase true` to avoid messy merge commits.
3. Install an editable version with developer requirements: `pip install -e ".[dev]"`.
4. Install the pre-commit hooks, which format and lint your code with [ruff] on every commit: `pip install pre-commit && pre-commit install`.
5. Make your change, including tests and documentation. See the [standards](https://mesa.readthedocs.io/latest/development/standards.html).
6. Run the tests and check coverage didn't go down: `pytest --cov=mesa tests/`.
7. Commit with a meaningful message (see [Tim Pope's guideline]), push to your fork, and [create a pull request].
8. Pick the bug or feature PR template and fill in every section. Link the issue or discussion it addresses.

Make sure your PR passes the [GH Actions build]. If you get stuck on tests, CI, or anything else, ask in the PR. We're happy to help.

## Using AI tools

AI tools are welcome. Our [Code of Conduct](https://github.com/mesa/mesa/blob/main/CODE_OF_CONDUCT.md#ai-and-llm-use) asks that you understand what you submit, stay in the driver's seat, and engage meaningfully. Write your motivation and reasoning in your own words, verify every claim yourself, and mention how you used AI in your PR. If you use an AI coding assistant, it will pick up our [AGENTS.md](AGENTS.md).

## Further reading

- [Developer guide](https://mesa.readthedocs.io/latest/development/): how we work, from problem to concept to code
- [Design principles and trade-offs](https://mesa.readthedocs.io/latest/development/principles.html)
- [Code, test, and documentation standards](https://mesa.readthedocs.io/latest/development/standards.html), including the deprecation policy and examples policy
- [Reviewing contributions](https://mesa.readthedocs.io/latest/development/review.html)
- [Project decisions](https://mesa.readthedocs.io/latest/development/decisions.html)
- [Roles and releases](https://mesa.readthedocs.io/latest/development/maintainers.html)

## Licensing

The license of this project is located in [LICENSE]. By submitting a contribution to this project, you are agreeing that your contribution will be released under the terms of this license.

## Special Thanks

A special thanks to the following projects who offered inspiration for this contributing file.

- [Django]
- [18F's FOIA]
- [18F's Midas]

[18f's foia]: https://github.com/18F/foia-hub/blob/master/CONTRIBUTING.md
[18f's midas]: https://github.com/18F/midas/blob/devel/CONTRIBUTING.md
[an issue]: https://github.com/mesa/mesa/issues
[ruff]: https://github.com/astral-sh/ruff
[clone your repository]: https://help.github.com/articles/cloning-a-repository/
[create a pull request]: https://help.github.com/articles/creating-a-pull-request/
[django]: https://github.com/django/django/blob/master/CONTRIBUTING.rst
[gh actions build]: https://github.com/mesa/mesa/actions/workflows/build_lint.yml
[google style guide]: https://google.github.io/styleguide/pyguide.html
[license]: https://github.com/mesa/mesa/blob/main/LICENSE
[discord]: https://discord.gg/UUGJvdtEJu
[mesa discussions]: https://github.com/mesa/mesa/discussions
[pep8]: https://www.python.org/dev/peps/pep-0008
[pre-commit]: https://github.com/pre-commit/pre-commit
[tim pope's guideline]: https://tbaggery.com/2008/04/19/a-note-about-git-commit-messages.html
