# Mesa Migration guide
This guide contains breaking changes between major Mesa versions and how to resolve them.

Non-breaking changes aren't included, for those see our [Release history](https://github.com/mesa/mesa/releases).

## Mesa 4.0.0
Mesa 4.0 removes several APIs from Mesa 3.x: [Simulator classes](#simulator-classes-removed) for the event-scheduling approach, [`seed`](#seed-parameter-removed) for `rng`, [`model.steps`](#model-steps-removed) for `model.time`, [`batch_run`](#batch-run-removed) for `Scenario`-based sweeps, [`mesa.space`](#mesa-space-removed) for `mesa.discrete_space`, and [`PropertyLayer`](#propertylayer-and-haspropertylayers-removed) for direct grid/cell exposure. Code still using them fails on 4.0, usually with an `ImportError`, `ModuleNotFoundError`, or `TypeError`. If you're upgrading from a 3.x release, run your test suite there first with `-W error::FutureWarning` and resolve every warning before moving to 4.0. In Mesa 3.5, of the APIs listed here only the Simulator classes and `seed` give that warning, so check your code for the others.

Install the 4.0 pre-release with `pip install -U --pre "mesa[rec]"` — plain `pip install -U "mesa[rec]"` (no `--pre`) resolves to the latest stable release instead, which is still Mesa 3.5.

### `agents_by_type` gives an empty set for a type without agents
`model.agents_by_type[Sheep]` no longer raises a `KeyError` if the model has no sheep yet. It gives an empty `AgentSet`, and sheep that you make later are added to it. So you don't have to check first whether there are any:

```python
# Old
if Sheep in model.agents_by_type:
    model.agents_by_type[Sheep].shuffle_do("step")

# New
model.agents_by_type[Sheep].shuffle_do("step")
```

**A parent class doesn't give an error anymore either.** Agents are only listed under their own class. If all your animals are sheep or wolves, `model.agents_by_type[Animal]` is empty, and `model.agents_by_type[Animal].shuffle_do("step")` does nothing. Use `model.agents.select(agent_type=Animal)` to get all animals.

- Ref: [PR #5507](https://github.com/mesa/mesa/pull/5507)

### `AgentSet.sort` sorts from low to high by default
`sort` now has `ascending=True` as its default, like `sorted` in Python and `sort_values` in pandas. It used to sort from high to low. **Code that doesn't pass `ascending` gets the opposite order, without an error.** Add `ascending=False` to keep the old order:

```python
# Old
richest_first = model.agents.sort("wealth")

# New
richest_first = model.agents.sort("wealth", ascending=False)
```

This also changes who acts first in `agents.sort(...).do("step")`. Calls that already pass `ascending` don't change.

- Ref: [PR #5465](https://github.com/mesa/mesa/pull/5465)

### `schedule_recurring` requires `schedule` as a keyword
You now always give the schedule and the priority of a recurring event by name, just like `at` and `after` in `schedule_event`. If you only need an interval, you can give a number. In Mesa 3.5, you can already use the keywords, but not the number.

```python
# Old
model.schedule_recurring(func, Schedule(interval=5), Priority.LOW)

# New
model.schedule_recurring(func, schedule=5, priority=Priority.LOW)
```

- Ref: [PR #5446](https://github.com/mesa/mesa/pull/5446)

### `AgentSet.to_list()` removed, and indexing stays

In Mesa 3.5 we said that indexing an `AgentSet` would be removed in 4.0, and that you should use `to_list()`. We changed our minds: indexing stays, and it's now fast. `to_list()` is removed instead, because `list(agents)` does the same:

```python
# Old
first_agent = model.agents.to_list()[0]
other = self.random.choice(model.agents.to_list())
agent_list = model.agents.to_list()

# New
first_agent = model.agents[0]
other = self.random.choice(model.agents)
agent_list = list(model.agents)
```

An index is a position and not the `unique_id` of an agent. After agents are removed or reordered, another agent can have that position, so keep a reference to an agent that you need again later.

If you add or remove agents in the same loop, make a list first, with `list(model.agents)`. Otherwise, the first index after each change is slow.

- Ref: [PR #5461](https://github.com/mesa/mesa/pull/5461)

### `model.agents` can't be changed directly

Adding or removing agents in `model.agents` or `model.agents_by_type` directly now raises a `TypeError`. Before, only that one set changed, so the two could hold different agents. This includes `add`, `discard`, `remove`, `clear`, and `select(..., inplace=True)`:

```python
# Old
model.agents.add(agent)
model.agents.remove(agent)
rich = model.agents.select(lambda a: a.wealth > 2, inplace=True)

# New
# not needed: creating an agent already adds it
agent.remove()
rich = model.agents.select(lambda a: a.wealth > 2)
```

You can still sort or shuffle `model.agents` in place, and change an `AgentSet` of your own.

- Ref: [PR #5458](https://github.com/mesa/mesa/pull/5458)

### A `CellCollection` is a sequence of cells

An index of a `CellCollection`, such as `grid.all_cells` or `cell.neighborhood`, is now a position, as in a list. It used to be a cell, and gave the agents in it. Use `cell.agents` for that:

```python
# Old
agents = grid.all_cells[cell]

# New
agents = cell.agents
```

`create_agents` and `AgentSet.set` now give each agent one of the cells, as with a list. If the number of cells and agents differ, they raise a `ValueError`. If they happen to match, you get no error, so check calls that pass a collection. To give every agent the whole collection, repeat it:

```python
# Old
agents.set("territory", cell.neighborhood)

# New
agents.set("territory", [cell.neighborhood] * len(agents))
```

- Ref: [PR #5467](https://github.com/mesa/mesa/pull/5467)

### Most options need a keyword
Most optional arguments can't be passed by position anymore, for example in spaces, `AgentSet`, `CellCollection`, `Schedule`, `RunConfiguration` and `schedule_recurring`. Old calls raise a `TypeError`. Add the name of the argument, which also works in Mesa 3:

```python
# Old
grid = OrthogonalMooreGrid((10, 10), True, random=self.random)
agents = AgentSet(agents, self.random)
cells = self.cell.get_neighborhood(2, True)
schedule = Schedule(5, 0, 100)

# New
grid = OrthogonalMooreGrid((10, 10), torus=True, random=self.random)
agents = AgentSet(agents, random=self.random)
cells = self.cell.get_neighborhood(2, include_center=True)
schedule = Schedule(5, start=0, end=100)
```

- Ref: [Discussion #5460](https://github.com/mesa/mesa/discussions/5460)

### Signals moved to `mesa.signals`
The main part of the signals is now stable. `computed_property`, `ObservableList`, `ListSignals`, `aggregate` and `emit` are still experimental, and are now in `mesa.experimental.signals`. The old imports still work, with a `FutureWarning`.

```python
# Old
from mesa.experimental.mesa_signals import Observable, computed_property, emit

# New
from mesa.experimental.signals import computed_property, emit
from mesa.signals import Observable
```

- Ref: [PR #5480](https://github.com/mesa/mesa/pull/5480)

### `Scenario` moved to `mesa.scenarios`
`Scenario` is now stable. The old import still works, with a `FutureWarning`. The rest of `mesa.experimental.scenarios` is still experimental, and stays there.

```python
# Old
from mesa.experimental.scenarios import Scenario

# New
from mesa.scenarios import Scenario
```

- Ref: [PR #5481](https://github.com/mesa/mesa/pull/5481)

### `model.agent_types` removed
The keys of `model.agents_by_type` are the same types:

```python
# Old
for agent_type in model.agent_types:
    model.agents_by_type[agent_type].shuffle_do("step")

# New
for agent_type in list(model.agents_by_type):
    model.agents_by_type[agent_type].shuffle_do("step")
```

Keep the `list()` if an agent of a new type can be created during the loop. Python raises a `RuntimeError` if a dictionary grows while you loop over it.

- Ref: [PR #5468](https://github.com/mesa/mesa/pull/5468)

### `Agent.advance()` removed
`Agent` had an `advance()` method that did nothing, for the `SimultaneousActivation` scheduler that was removed in Mesa 3.0. An `advance()` method of your own still works. If you call `do("advance")` on agents that don't all have one, add it to the classes that don't:

```python
class Rock(Agent):
    def advance(self):
        pass
```

Also remove any call to `super().advance()` in a direct subclass of `Agent`.

- Ref: [PR #5468](https://github.com/mesa/mesa/pull/5468)

### Portrayal dictionaries removed
These ways to style a space give a `FutureWarning` in Mesa 3.5 and are now removed:

- Returning a dictionary from an agent portrayal function. Return an `AgentPortrayalStyle`.
- Passing a dictionary to `setup_property_layer`. Pass a `PropertyLayerStyle`, or a function that gets the name of a layer and returns a `PropertyLayerStyle`, or `None` to leave that layer out.
- Passing a portrayal to `draw_agents` or `draw_property_layer`. Use `setup_agents` and `setup_property_layer` first.

```python
# Old
def agent_portrayal(agent):
    return {"color": "red", "size": 30}

renderer.draw_agents(agent_portrayal)
renderer.draw_property_layer({"sugar": {"colormap": "viridis", "colorbar": False}})

# New
def agent_portrayal(agent):
    return AgentPortrayalStyle(color="red", size=30)

def property_layer_portrayal(layer):
    if layer == "sugar":
        return PropertyLayerStyle(colormap="viridis", colorbar=False)

renderer.setup_agents(agent_portrayal).draw_agents()
renderer.setup_property_layer(property_layer_portrayal).draw_property_layer()
```

- Ref: [PR #3144](https://github.com/mesa/mesa/pull/3144) (deprecation)

### `make_plot_measure` removed

It was renamed to `make_plot_component` in Mesa 3.0, and gives a `FutureWarning` in Mesa 3.5:

```python
# Old
from mesa.visualization.components.matplotlib_components import make_plot_measure

# New
from mesa.visualization import make_plot_component
```

- Ref: [PR #2446](https://github.com/mesa/mesa/pull/2446) (deprecation)

### Plots show a state of the model

`make_plot_component` no longer reads the `DataCollector`. Add what you want to plot to `model.states`, and use the name of that state for the plot. If a reporter is a function, make it a property of the model:

```python
# Old
class MyModel(Model):
    def __init__(self):
        super().__init__()
        self.datacollector = DataCollector({"Wolves": lambda m: len(m.agents_by_type[Wolf])})
        self.datacollector.collect(self)

    def step(self):
        ...
        self.datacollector.collect(self)

make_plot_component("Wolves")

# New
class MyModel(Model):
    def __init__(self):
        super().__init__()
        self.states.track_model("population", fields=["n_wolves", "n_sheep"])

    @property
    def n_wolves(self):
        return len(self.agents_by_type[Wolf])

make_plot_component("population")
```

A plot shows all fields of the state, or only the ones that you give:

```python
make_plot_component("population", {"n_wolves": "tab:orange"})
```

A name such as `"Water depth (cm)"` can't be an attribute. Set it as the label of the plot instead:

```python
make_plot_component(
    "water", "depth", post_process=lambda ax: ax.set_ylabel("Water depth (cm)")
)
```

The first value of a field sets its type. If a value starts at `0` and can be `0.5` later, start it at `0.0`, or give its type with `schema={"depth": float}` in `track_model`.

The x-axis is now the time of the model, and was the number of the row in the `DataCollector`. A plot has one point for each time unit, which is added when the model leaves that time. So the values are from after all events at that time, also after events that run after `step()`, and the current time isn't in the plot yet.

A plot starts when the page opens. If the model already ran before that, the plot doesn't show those steps.

- Ref: [Discussion #4484](https://github.com/mesa/mesa/discussions/4484)

### `SolaraViz` can draw the space from snapshots

`SolaraViz` can also draw the space from the last snapshot of a `Recorder`, so that it shows the same moment as the plots. Give `setup_agents` the names of the attributes that your portrayal uses:

```python
# Old
def agent_portrayal(agent):
    if isinstance(agent, Wolf):
        return AgentPortrayalStyle(color="red")
    return AgentPortrayalStyle(color="green" if agent.fully_grown else "brown")

renderer = SpaceRenderer(model).setup_agents(agent_portrayal)

# New
def agent_portrayal(agent):
    if agent.agent_type == "Wolf":
        return AgentPortrayalStyle(color="red")
    return AgentPortrayalStyle(color="green" if agent.fully_grown else "brown")

renderer = SpaceRenderer(model).setup_agents(agent_portrayal, "fully_grown")
```

The portrayal then gets a row of the snapshot instead of the agent:

- It has `x`, `y`, the name of the class as `agent_type`, and the attributes that you named. If it uses an attribute that the agent doesn't have, it gets an error, as with the agent itself.
- An attribute has to be a number, a string, a boolean or an `Enum`. An `Enum` is stored as its name, so compare with `State.INFECTED.name`. An `IntEnum` stays a number. For anything else, such as `len(agent.neighbors)`, add a property to the agent.
- The page draws a time once the model leaves it, just like the plots. So the space doesn't change yet after the first step.

If you don't give names, your portrayal still gets the agent, and the page draws the space as it is now. Property layers follow the agents. If you only draw layers, the page always uses snapshots.

### `JupyterViz` alias removed

`JupyterViz` was renamed to `SolaraViz` in Mesa 3.0. The old name has now been removed.

```python
# Old
from mesa.visualization import JupyterViz

# New
from mesa.visualization import SolaraViz
```

### Grid movement directions follow the physical x/y axes

`Grid2DMovingAgent` and `HexGridMovingAgent` now use direction names that agree
with the physical positions of cells: x increases to the east (right), and y
increases to the north (up). Previously, `Grid2DMovingAgent` treated the first
coordinate as the vertical axis and the second as the horizontal axis, while its
vertical signs also disagreed with the visualization. The hex-grid diagonal
directions and their north/south aliases had the opposite vertical orientation.

This changes the destination of existing calls to `move()` and can change
simulation results. For `Grid2DMovingAgent`, the new offsets are:

| Direction aliases | Old offset | New offset |
| --- | --- | --- |
| north, n, up | `(-1, 0)` | `(0, 1)` |
| south, s, down | `(1, 0)` | `(0, -1)` |
| east, e, right | `(0, 1)` | `(1, 0)` |
| west, w, left | `(0, -1)` | `(-1, 0)` |
| northeast, ne, upright | `(-1, 1)` | `(1, 1)` |
| northwest, nw, upleft | `(-1, -1)` | `(-1, 1)` |
| southeast, se, downright | `(1, 1)` | `(1, -1)` |
| southwest, sw, downleft | `(1, -1)` | `(-1, -1)` |

For example, code that used `move("north")` now moves toward increasing y. To
retain the old displacement, use the old relative offset explicitly:

```python
# Old Grid2DMovingAgent behavior: north changed the first coordinate by -1
agent.move_relative((-1, 0))

# New physical direction
agent.move("north")  # equivalent to move_relative((0, 1))
```

For `HexGridMovingAgent`, east and west are unchanged. The diagonal offsets and
north/south aliases are reflected vertically in both row-parity maps:

| Row parity | Direction aliases | Old offset | New offset |
| --- | --- | --- | --- |
| Even | northwest, nw, north, n | `(0, -1)` | `(0, 1)` |
| Even | northeast, ne | `(1, -1)` | `(1, 1)` |
| Even | southwest, sw, south, s | `(0, 1)` | `(0, -1)` |
| Even | southeast, se | `(1, 1)` | `(1, -1)` |
| Odd | northwest, nw, north, n | `(-1, -1)` | `(-1, 1)` |
| Odd | northeast, ne | `(0, -1)` | `(0, 1)` |
| Odd | southwest, sw, south, s | `(-1, 1)` | `(-1, -1)` |
| Odd | southeast, se | `(0, 1)` | `(0, -1)` |

The `north`/`n` alias continues to select the northwest neighbor and the
`south`/`s` alias the southwest neighbor; their physical vertical directions
now match the names.

- Ref: [Issue #4476](https://github.com/mesa/mesa/issues/4476), [PR #4672](https://github.com/mesa/mesa/pull/4672)

### `ContinuousSpaceAgent` takes `model` first and requires a `position`
`ContinuousSpaceAgent` now takes `(model, space)` instead of `(space, model)`, so `model` comes first as in every other agent class and `create_agents` works.

A new `ContinuousSpaceAgent` used to start with an uninitialized position, or with the position of an agent that was removed earlier, until you set it. It could be returned as a neighbor before it was placed. `position` is now a required keyword-only argument, so an agent has a valid position from the moment it exists. The position is checked (shape, bounds, torus wrapping) before the agent is added to the model or the space, so an invalid position raises and leaves no agent and no row behind.

Subclasses must pass `position` to `super().__init__`, and code that created an agent and then set `agent.position` must pass it at creation.

```python
# Old
agent = MyAgent(space, model)
agent.position = (1.0, 2.0)

class MyAgent(ContinuousSpaceAgent):
    def __init__(self, space, model):
        super().__init__(space, model)

# New
agent = MyAgent(model, space, position=(1.0, 2.0))

class MyAgent(ContinuousSpaceAgent):
    def __init__(self, model, space, position):
        super().__init__(model, space, position=position)
```

- Ref: [Issue #4390](https://github.com/mesa/mesa/issues/4390), [PR #4393](https://github.com/mesa/mesa/pull/4393), [Issue #5007](https://github.com/mesa/mesa/issues/5007), [PR #5017](https://github.com/mesa/mesa/pull/5017)

### `ContinuousSpaceAgent.position` is a copy
Reading `agent.position` now gives a copy. It used to be part of the array of the space, so changing one coordinate moved the agent, without a check on the bounds. **Now that does nothing, and gives no error.** Assign a position to move the agent. `agent.position += step` still works.

```python
# Old
agent.position[0] += 1

# New
agent.position += (1, 0)
```

A position that you saved also doesn't follow the agent anymore. Read `agent.position` again when you need it.

- Ref: [PR #4258](https://github.com/mesa/mesa/pull/4258)

### `ContinuousSpace.calculate_distances` returns the agents first
It now returns `agents, distances`, like `get_agents_in_radius` and `get_k_nearest_agents`. It also no longer passes extra arguments, such as `metric`, to SciPy. A torus ignored those without an error.

```python
# Old
distances, agents = space.calculate_distances(point)
distances, agents = space.calculate_distances(point, metric="cityblock")

# New
agents, distances = space.calculate_distances(point)
differences = space.calculate_difference_vector(point)
distances = np.abs(differences).sum(axis=1)  # also works on a torus
```

Code that still uses the old order usually gives a `TypeError`, but comparing with `==` or `!=` doesn't: `distances == 0` is then always `False`, without an error. So check every call.

- Ref: [Discussion #5402](https://github.com/mesa/mesa/discussions/5402)

### `ContinuousSpace.agent_positions` is read-only
Writing to this array moved agents without a check on the bounds. Now it raises a `ValueError`. Assign to `agent.position` instead.

```python
# Old
space.agent_positions += steps

# New
for agent, step in zip(space.active_agents, steps):
    agent.position += step
```

- Ref: [Discussion #5402](https://github.com/mesa/mesa/discussions/5402)

### Agent tooltip columns and post-processing

In the Altair backend, agent tooltip values are stored in columns named
`tooltip_{key}`, using `str(key)` for the label. For example, `tooltip={"wealth": 5}`
adds a `tooltip_wealth` column to the agent chart's dataframe. The displayed hover
label is still `wealth`. Tooltip values do not overwrite rendering columns such
as `x`, `y` or `size`.

Post-processing code that previously used the original tooltip key as a column
name must use the prefixed name instead. For example, on the agent chart:

```python
def post_process(agent_chart):
    return agent_chart.transform_filter("datum.tooltip_wealth > 0")
```

If the renderer combines several charts into layers, apply the change to the
agent layer. Dataframe column names preserve punctuation in keys. When using
these names in an Altair encoding, escape dots, brackets and backslashes so
Vega-Lite treats the name as a literal field rather than a nested path. Tooltip
encodings created by Mesa already do this. Different tooltip keys must have
distinct string labels: keys such as `1` and `"1"` in the same chart raise
`ValueError` rather than silently replacing one another.

### A model draws from a copy of the generator it is given
`model.rng` is now a copy of the NumPy `Generator` passed as `rng` or in a `Scenario`, so running a model no longer advances that generator. Models given the same generator, or the same `Scenario`, now get the same draws instead of sharing one stream, and running a scenario twice gives the same results. For different streams, give each model its own seed or a generator from `generator.spawn()`.

```python
generator = np.random.default_rng(42)

# Old
Model(rng=generator).rng.random() == Model(rng=generator).rng.random()  # False

# New
Model(rng=generator).rng.random() == Model(rng=generator).rng.random()  # True
first, second = generator.spawn(2)
Model(rng=first).rng.random() == Model(rng=second).rng.random()  # False
```

Replications created in a loop from one generator are now all the same run, and nothing warns about it. Give each replication its own generator from `rng.spawn()`.

```python
rng = np.random.default_rng(42)

# Old: ten different runs
models = [Model(rng=rng) for _ in range(10)]

# New: the loop above gives ten identical runs, so spawn one generator per run
models = [Model(rng=child) for child in rng.spawn(10)]
```

- Ref: [PR #4772](https://github.com/mesa/mesa/pull/4772)

### `model.random` is seeded from 128 bits
In Mesa 3, an integer seed was passed to `model.random` as it is. Now `model.random` is seeded with 128 bits that NumPy derives from the seed. A model that draws from `model.random`, also through a method such as `shuffle_do`, gives different results for the same seed than in Mesa 3. With an integer seed, draws from `model.rng` don't change.

To repeat a run from Mesa 3, also seed `model.random` with the integer you used:

```python
super().__init__(rng=42)
self.random.seed(42)  # the same random numbers as in Mesa 3
```

This only works for integers. A NumPy generator or a list raises a `TypeError`.

- Ref: [Issue #4920](https://github.com/mesa/mesa/issues/4920)

### Subclasses of `Scenario` are dataclasses
Python's rules for dataclasses now decide what is a parameter of a `Scenario` subclass. You don't add the `@dataclass` decorator yourself. Several mistakes that went unnoticed before now raise an error:

- A class with parameters only accepts those, so a wrong name raises a `TypeError`. `Scenario(rng=42, density=0.8)` still accepts any parameter.
- A parameter without a default has to be given.
- A list, dictionary, set or NumPy array can't be a default, because all scenarios would share it. Use `dataclasses.field(default_factory=...)` instead.
- `seed` isn't accepted as a parameter, because it didn't seed anything. Use `rng`. A class can't use `rng`, `scenario_id`, `replication_id` or `seed_sequence` as the name of an attribute either.

An attribute without a type hint isn't a parameter and gives a warning. A constant that is marked as `ClassVar` is no longer saved as a parameter.

```python
# Old
class City(Scenario):
    people: int = 10
    max_tax: float = 1.0  # a constant, but saved as a parameter
    roads: list = []      # shared by all scenarios

City(rng=42, persons=20)  # no error, and people is still 10

# New
class City(Scenario):
    people: int = 10
    max_tax: ClassVar[float] = 1.0
    roads: list = field(default_factory=list)

    @property
    def households(self):
        return self.people / 2

    def __post_init__(self):
        if self.people < 1:
            raise ValueError("people must be positive")

City(rng=42, persons=20)  # TypeError: City has no parameter 'persons'
```

`__post_init__` is new. It can check the values, but it can't set them, because the scenario is already frozen. Use a `property` for a value that follows from the parameters.

- Ref: [PR #5255](https://github.com/mesa/mesa/pull/5255)

### An interval function of a `Schedule` also gets the time
If the `interval` of a `Schedule` is a function, it is now called with the model and the time, instead of only the model. For a recurring event this is `model.time`. A schedule can also be used to record a state or clear a table. The time can then lie between two events, where `model.time` is still the time of the last event.

```python
# Old
Schedule(interval=lambda model: max(1.0, 4.0 - model.time * 0.3))

# New
Schedule(interval=lambda model, time: max(1.0, 4.0 - time * 0.3))
```

### `Event`: `time`, `priority` and `unique_id` are read-only
Changing one of these on a scheduled event left it in the wrong place in the event list, so events could run in the wrong order. It now raises an `AttributeError`. To move an event, cancel it and schedule a new one.

```python
# Old
event.time = 12

# New
event.cancel()
event = model.schedule_event(callback, at=12)
```

- Ref: [Issue #5309](https://github.com/mesa/mesa/issues/5309)

### `EventGenerator`: `stop()` and `start()` removed, `cancel()` added
Recurring events follow the same lifecycle words as events and actions: `cancel()` ends a generator for good, `pause()` holds it and `resume()` continues it. `stop()` used to look final but could be restarted with `start()`; it is removed. `start()` is private: the model starts every generator it creates in `schedule_recurring()`. A fresh run is a new generator.

`pause()`, `resume()` and `cancel()` return whether they did something, and the new `state` property (an `EventGeneratorState`) tells the outcomes apart. `resume()` on a generator in a final state raises `ValueError` instead of doing nothing. A fixed `Schedule.interval` must now be finite.

Inside the callback, `execution_count` already includes the current run, and `next_scheduled_time` is `None` until the next run is scheduled. A callback that checked `execution_count == 0` to detect its first run should check `== 1` instead.

```python
# Old
gen = model.schedule_recurring(func, Schedule(interval=5.0))
gen.stop()               # restartable with gen.start()
gen.stop(); gen.start()  # restart

gen = EventGenerator(model, func, Schedule(interval=5.0)).start()

# New
gen = model.schedule_recurring(func, schedule=5.0)
gen.pause()
gen.resume()  # continue later, at now + interval
gen.cancel()  # final
```

- Ref: [Discussion #4120](https://github.com/mesa/mesa/discussions/4120)

### `Grid.select_random_empty_cell` raises `SpaceException` on a full grid
On a full grid, `select_random_empty_cell` on `OrthogonalMooreGrid`, `OrthogonalVonNeumannGrid` and `HexGrid` now raises `SpaceException` instead of `ValueError`, matching `Network` and `VoronoiGrid`.

```python
from mesa.exceptions import SpaceException

# Old
try:
    cell = grid.select_random_empty_cell()
except ValueError:
    ...

# New
try:
    cell = grid.select_random_empty_cell()
except SpaceException:
    ...
```

- Ref: [PR #4032](https://github.com/mesa/mesa/pull/4032)

% The warnings of Mesa 3.5 link to the old title of this section
(grids-don-t-add-or-remove-cells)=
### Only a `Network` can add and remove cells
`add_cell` and `remove_cell` are now methods of `Network` only. A grid has a fixed set of cells, and after `remove_cell` its random cell selection could still return the removed cell. A cell that was added to a `VoronoiGrid` had no polygon and no neighbors, and after removing a cell the polygons of the others left a hole. Make a new `VoronoiGrid` with other centroids instead.

`network.add_cell` now raises if the cell has no position, if it isn't of the cell class of the network, or if the network already has a cell for that node. A cell without a position couldn't be drawn, and `find_nearest_cell` never found it. The cell gets the capacity and the random number generator of the network if it has none. `add_connection` raises if one of the cells isn't in the space.

```python
# Old
network.add_cell(Cell("new", capacity=5, random=model.random))

# New
network.add_cell(NetworkCell("new", position=(0.5, 1.0)))
```

- Ref: [PR #4107](https://github.com/mesa/mesa/pull/4107), [Issue #4319](https://github.com/mesa/mesa/issues/4319)

### Cell capacity must be an integer
The `capacity` of `OrthogonalMooreGrid`, `OrthogonalVonNeumannGrid`, `HexGrid`, `Network` and `VoronoiGrid` must now be a Python or NumPy integer, or `None` for no limit. A float raises a `TypeError`, and a negative capacity raises a `ValueError`. A capacity counts agents, so a fraction has no meaning, and `None` is the one way to say there is no limit.

This also applies to a capacity function passed to `VoronoiGrid`, which computes each cell's capacity from its area. It must return an integer or `None`, so a function such as `lambda area: area // 10` now has to convert its result, for example `lambda area: int(area // 10)`.

```python
# Old
grid = OrthogonalMooreGrid((10, 10), capacity=math.inf, random=model.random)

# New
grid = OrthogonalMooreGrid((10, 10), capacity=None, random=model.random)
```

- Ref: [PR #4405](https://github.com/mesa/mesa/pull/4405)

### `Cell.position` is read-only
`cell.position` can no longer be assigned, and the array it returns can't be changed in place, on every space. A space also stores its cells' positions in its KD-tree, so moving a cell left `find_nearest_cell` working from the old position. To get a position based on a cell's position, make a new array.

```python
# Old
target = cell.position
target += step

# New
target = cell.position + step
```

- Ref: [PR #4604](https://github.com/mesa/mesa/pull/4604)

### Grid cell positions are cell centers
`Cell.position` of a cell in an `OrthogonalMooreGrid` or `OrthogonalVonNeumannGrid` is now the center of the cell instead of its corner. Cell `(5, 5)` used to report `[5., 5.]` and now reports `[5.5, 5.5]`. This matches `HexGrid` and `VoronoiGrid`, which always reported centers, and it puts the position strictly inside the cell, so that `grid.find_nearest_cell(cell.position)` returns the same cell at any cell size. `cell.coordinate` is unchanged, and the position array of a grid cell can no longer be modified in place.

```python
# Old
x, y = cell.position  # 5.0, 5.0: the integer index, as floats

# New
x, y = cell.coordinate  # 5, 5: the index
x, y = cell.position  # 5.5, 5.5: the center of the cell
```

Grids also take two new arguments, `cell_size` and `origin`, that place them in the same coordinates as other spaces. A 50 by 50 grid with `cell_size=2.0` covers the same area as a `ContinuousSpace` of 100 by 100. The visualization still draws orthogonal grids in cell coordinates, so a portrayal on one of those grids positions agents by `cell.coordinate`, not `cell.position`. To give a grid the bounds and the torus of a `ContinuousSpace`, use `OrthogonalMooreGrid.covering(space, cell_size=2)`.

- Ref: [Discussion #2585](https://github.com/mesa/mesa/discussions/2585)

### A `Network` keeps its own copy of the graph
`Network` now copies the graph that you pass, and `network.G` is a view that can't be changed. Changing the graph directly used to leave the cells as they were, so the two no longer matched. Use the methods of the network instead, which change both. `add_cell` and `add_connection` also take attributes for the node or the edge. You can still change the attributes of nodes and edges through `network.G`.

```python
# Old
network.add_connection(a, b)
graph.edges["a", "b"]["weight"] = 2

# New
network.add_connection(a, b, weight=2)
network.G.edges["a", "b"]["weight"] = 3
```

Setting an attribute on your own graph after you made the network no longer has an effect on the network, and gives no error. Set it through `network.G`, as in the last line above.

A `Network` can no longer be made from a multigraph or from a graph with self-loops, because a cell has at most one connection to another cell and none to itself. Some graph generators of NetworkX return such a graph. You can solve it before you make the network:

```python
graph = nx.Graph(graph)  # or nx.DiGraph for a directed graph
graph.remove_edges_from(list(nx.selfloop_edges(graph)))
network = Network(graph, random=model.random)
```

If there are several edges between two nodes, the new graph has a mix of their attributes. If you need one of them, remove the others before you convert the graph.

OSMnx also returns street networks as multigraphs. Use `osmnx.convert.to_digraph(graph)` in place of `nx.DiGraph(graph)`, because it keeps the shortest road between two nodes. Make the network from the converted copy, and keep the original graph for finding routes and for the functions of OSMnx.

### Connections between cells go both ways
`cell.connect` and `cell.disconnect` now change both cells. They used to change only the cell they were called on, while `add_connection` and `remove_connection` of a space already changed both. Only a `Network` with a directed graph has connections that go one way.

```python
# Old
cell.connect(other)
other.connect(cell)

# New
cell.connect(other)
```

If you call `disconnect` on both cells, remove the second call, because it now raises a `ConnectionMissingException`. A cell can no longer be connected to itself, so `cell.connect(cell)` and `space.add_connection(cell, cell)` raise a `ValueError`.

A grid or a `VoronoiGrid` can no longer have a connection that only goes one way, such as a ledge that agents can only go down. `b.disconnect(a)` used to leave the way from `a` to `b` open, and now closes both without an error. Use a `Network` with a directed graph for this, or check the direction in the code that moves your agents.

If your own cell class overrides `connect`, note that a space no longer calls it while it is built.

The cells of a `Network` can't be connected directly anymore, because that left the graph of the network unchanged. `connect` and `disconnect` of a `NetworkCell` raise a `TypeError`. Use `network.add_connection` and `network.remove_connection` instead.

### Cell connections are keyed by coordinate
`Cell.connections` is now keyed by the coordinate of the neighboring cell in every space. Grids used to key it by the offset to the neighbor, so the same lookup now returns a different cell, without an error. On a 3 by 3 grid, `grid[1, 1].connections[(0, 1)]` used to be the cell at `(1, 2)`, one step away in the direction `(0, 1)`, and is now the cell at `(0, 1)`. Because the keys are coordinates, `add_connection` can no longer overwrite an existing neighbor that happened to share a key.

On a grid, use the new `Cell.directions` for the old lookup by offset. It maps each offset to the neighbor in that direction, including across the edge of a torus. Cells outside a grid have no directions, so `directions` raises an `AttributeError` for them.

```python
# Old
neighbor = cell.connections[(0, 1)]  # the neighbor in direction (0, 1)

# New
neighbor = cell.directions[(0, 1)]  # the neighbor in direction (0, 1)
neighbor = cell.connections[(1, 2)]  # the neighbor at coordinate (1, 2)
```

Two related changes:

- `Cell.connect` no longer takes a `key` argument. A connection is always keyed by the coordinate of the other cell.
- `CellAgent.move_relative` uses `directions`, so it only works for agents in a grid. In a `Network` or `VoronoiGrid` it now raises a `TypeError`. Move the agent with `agent.cell = ...` instead.

- Ref: [PR #4361](https://github.com/mesa/mesa/pull/4361)

### Every discrete space has its own cell class
The cells of a grid are now of the class `GridCell`, those of a network of the class `NetworkCell`, and those of a Voronoi grid of the class `VoronoiCell`. `Cell` holds what they have in common. A cell class of your own has to be a subclass of the one for your space. Any other class raises a `TypeError`.

```python
# Old
class Station(Cell): ...

network = Network(graph, cell_klass=Station, random=model.random)

# New
class Station(NetworkCell): ...

network = Network(graph, cell_klass=Station, random=model.random)
```

`Cell.properties` is removed. Only `VoronoiGrid` used it, and its cells now have the attributes `polygon` and `area`. If you kept values of your own in `properties`, use a property layer, or a cell class with an extra attribute.

```python
# Old
area = cell.properties["area"]
cell.properties["temperature"] = 20

# New
area = cell.area
grid.create_property_layer("temperature")
cell.temperature = 20
```

- Ref: [Issue #4319](https://github.com/mesa/mesa/issues/4319)

### `VoronoiGrid` uses scipy and clips cells to bounds
`VoronoiGrid` now builds its triangulation with `scipy.spatial.Delaunay` instead of a vendored implementation. Neighbours along the hull that used to be missed are now connected, and the order of `cell.connections` changes, so seeded runs give different results. Cells on the hull used to reach far past the centroids, with areas in the millions. Their polygons are now clipped to the new `bounds` argument, which defaults to the bounding box of the centroids. The `Delaunay` class and the `triangulation`, `voronoi_coordinates` and `regions` attributes are removed; use `cell.polygon` instead.

```python
# Old
grid = VoronoiGrid(centroids, capacity_function=round_float)  # huge capacity on the hull

# New
grid = VoronoiGrid(centroids, capacity=round_float, bounds=[[0, 100], [0, 100]])
```

The `capacity_function` argument is removed; pass the function as `capacity`. It used to default to `round_float`, so `VoronoiGrid(centroids)` gave each cell a capacity based on its area. Now the cells have no limit unless you pass a `capacity`.

- Ref: [PR #3544](https://github.com/mesa/mesa/pull/3544), [PR #4219](https://github.com/mesa/mesa/pull/4219)

### Experimental meta-agents API reworked

Meta-agents still live in `mesa.experimental.meta_agents`, but the API has been rewritten. The old helpers (`create_meta_agent`, unbound `MetaAgent(...)`, `agent.meta_agent`, `agent.meta_agents`, and `constituting_*` mutators) are gone. A membership manager on the model tracks who belongs to which group; read and write memberships only through `model.meta_agents`.

```python
# Old
from mesa.experimental.meta_agents.meta_agent import create_meta_agent

group = create_meta_agent(model, "Team", [alice, bob], Agent)
alice.meta_agent
group.add_constituting_agents([carol])
list(group.agents)

# New
from mesa.experimental.meta_agents import MetaAgents

model.meta_agents = MetaAgents(model)
model.meta_agents.create("Team", [alice, bob])
model.meta_agents.groups_of(alice)
model.meta_agents.add_member("Team", carol)
model.meta_agents.members_of("Team")
```

`find_combinations` and `evaluate_combination` remain as discovery helpers but are now staticmethods on `MetaAgents`; the module-level imports are gone. Call them through the membership manager.

```python
# Old
from mesa.experimental.meta_agents.meta_agent import find_combinations

combinations = find_combinations(model, agents, size=2, evaluation_func=score)

# New
combinations = model.meta_agents.find_combinations(
    agents, size=2, evaluation_func=score
)
```

### Simulator classes removed
The experimental `Simulator`, `ABMSimulator`, and `DEVSimulator` classes, and the `mesa.experimental.devs` package that contained them, have been removed outright. They were deprecated in Mesa 3.5.0 (see "Event scheduling and time advancement" under the Mesa 3.5.0 section below) in favor of scheduling methods defined directly on `Model`. The lower-level primitives they were built on — `Event`, `EventGenerator`, `EventList`, `Priority`, `Schedule` — are unaffected and still live in the stable `mesa.time` module.

```python
# Old
from mesa.experimental.devs.simulator import ABMSimulator

simulator = ABMSimulator()
simulator.setup(model)
simulator.run_for(100)

# New
model.run_for(100)
```

```python
# Old
from mesa.experimental.devs.simulator import DEVSimulator

simulator = DEVSimulator()
simulator.setup(model)
simulator.schedule_event_absolute(model.on_event, time=10.5)
simulator.run_for(50)

# New
model.schedule_event(model.on_event, at=10.5)
model.run_for(50)
```

`simulator.time` becomes `model.time`; a simulator-scheduled recurring event becomes `model.schedule_recurring(function, schedule=...)`. Note that `schedule_event`'s callback must be a bound method (or another object that supports weak references) — a bare lambda raises `ValueError`, since the event system only holds a weak reference to it and needs somewhere durable to hold the strong one. To pass arguments to the callback, `schedule_event` and `schedule_recurring` take `function_args` and `function_kwargs`, which the event passes on when it runs. For example `model.schedule_event(model.on_event, at=10.5, function_args=[agent])` passes `agent` to `on_event`.

- Ref: Deprecated in [PR #3277](https://github.com/mesa/mesa/pull/3277), removed in [PR #3530](https://github.com/mesa/mesa/pull/3530), tracked in [Issue #3132](https://github.com/mesa/mesa/issues/3132)

### `seed` parameter removed
`Model.__init__()` no longer accepts `seed`. Pass a seed (or a NumPy `Generator`) via `rng` instead, directly or through a `Scenario`.

```python
# Old
model = MyModel(seed=42)

# New
model = MyModel(rng=42)
```

- Ref: [PR #3318](https://github.com/mesa/mesa/pull/3318)

### `Model.reset_rng()` and `Model.reset_randomizer()` removed
To repeat a run, create a new model with the same `rng`. To reseed a model during a run, set its generators directly.

```python
# Old
model.reset_rng(42)
model.reset_randomizer(42)

# New
model.rng = np.random.default_rng(42)
model.random.seed(42)
```

- Ref: [PR #3318](https://github.com/mesa/mesa/pull/3318), [PR #3493](https://github.com/mesa/mesa/pull/3493)

### `model.steps` removed
The integer step counter is gone in favor of the time-centric model. Use `model.time`, which Mesa now advances directly.

```python
# Old
if model.steps >= 100:
    ...

# New
if model.time >= 100:
    ...
```

- Ref: [PR #3328](https://github.com/mesa/mesa/pull/3328)

### `model.time` can't be set
Assigning to `model.time` now raises an `AttributeError`. It moved the clock, but not the step schedule or any other scheduled event. A model that set its start time to 100 therefore first ran 100 steps at the times before that, and a model that set its time back to 0 ran no steps at all.

Time now only moves when the model runs. If your model keeps its own time, for example with `self.time += 1` in `step()`, use another name for it, such as `self.hours`. If your model starts at another moment, such as a year, keep that in an attribute of your own. To start over, create a new model.

A model class can't define its own `time` either, for example as a property that returns a date. This raises a `TypeError` when the class is created. Use another name instead.

```python
# Old
class MyModel(Model):
    def __init__(self):
        super().__init__()
        self.time = 2020

# New
class MyModel(Model):
    def __init__(self):
        super().__init__()
        self.start_year = 2020

    @property
    def year(self):
        return self.start_year + self.time
```

- Ref: [Issue #4879](https://github.com/mesa/mesa/issues/4879)

### Calling `model.step()` raises an error
`step()` now only says what happens in a step. To advance the model, use `run_for()` or `run_until()`. Calling `model.step()` from your own loop raises a `RuntimeError`.

```python
# Old
for _ in range(100):
    model.step()

# New
model.run_for(100)
```

If you do something between the steps, use `model.run_for(1)` in the loop. Defining `step()` in your model doesn't change, and neither does calling `super().step()` in it.

While the model runs, `step()` is now an ordinary method. An event can call it, for example with `self.schedule_event(self.step, at=1.5)` for an extra step.

- Ref: [Discussion #4977](https://github.com/mesa/mesa/discussions/4977)

### `model.data_registry` is now `model.states`
The experimental data collection has new names. `model.data_registry` is now `model.states`, and `track_model` no longer takes the model. `DataRecorder` is now `Recorder`, `JSONDataRecorder` is `JSONRecorder`, and so on. You now start a recording with `recorder.record`. It returns a dataset, and that is where you get the data from.

```python
# Old
recorder = DataRecorder(model)
model.data_registry.track_agents(model.agents, "agent_data", "wealth").record(recorder)
model.data_registry.track_model(model, "model_data", "gini").record(
    recorder, configuration=DatasetConfig(start_time=4, interval=2)
)
...
recorder.get_table_dataframe("model_data")

# New
from mesa.time import Schedule

recorder = Recorder(model)
agent_data = recorder.record(
    model.states.track_agents(model.agents, "agent_data", fields="wealth")
)
model_data = recorder.record(
    model.states.track_model("model_data", fields="gini"),
    schedule=Schedule(interval=2, start=4),
)
...
model_data.to_pandas()
```

A `Schedule` now says when to record, instead of a `DatasetConfig`. So `start_time` is now `start` and `end_time` is now `end`.

If you used an alpha release of Mesa 4, `record` has changed as well:

- Use a `Schedule` instead of a `RecordingPolicy`, and `schedule=5` instead of `interval=5`. Use `schedule=None` instead of `interval=None`. `repeat_unchanged` is now an argument of `record`, and `dataset.policy` is now `dataset.schedule`.
- Without a `start`, recording and clearing a table now begin at the current time. Before, the times were counted from time 0. This only makes a difference if you start during a run.
- A `start` in the past now raises a `ValueError`. Before, the earlier times were skipped.

`JSONRecorder`, `ParquetRecorder` and `SQLRecorder` now raise if there is already a file or table for a dataset, so you can't lose the data of an earlier run by accident. Use `if_exists="replace"` to replace it, as before.

- Ref: [PR #5168](https://github.com/mesa/mesa/pull/5168)

### `model.states` is used by Mesa
Your model can't have an attribute `states` of its own anymore. Assigning to `self.states` raises an `AttributeError`, and a model class that defines its own `states` raises a `TypeError`. If your model keeps states of its own, use another name for them.

```python
# Old
self.states = ["susceptible", "infected", "recovered"]

# New
self.agent_states = ["susceptible", "infected", "recovered"]
```

- Ref: [PR #5168](https://github.com/mesa/mesa/pull/5168)

### `model.running` and `Model.run_model()` replaced by `stop()`
If your model ended its own run by setting `self.running = False`, call `self.stop()` instead. Setting `self.running = False` or reading `model.running` now raises an `AttributeError`. Setting it to `True` does nothing, so you can remove that line.

```python
# Old
def step(self):
    ...
    if self.done:
        self.running = False

# New
def step(self):
    ...
    if self.done:
        self.stop()
```

To run until the model stops itself, replace `model.run_model()` or the old step loop with a loop that checks `model.stopped`.

```python
# Old
while model.running:
    model.step()

# New
while not model.stopped:
    model.run_for(1)
```

If you also want a time limit, run for up to 100 time units and end the run even if the model hasn't stopped itself.

```python
model.run_for(100)
model.stop()
```

Calling `stop()` during an event lets that event finish and skips all remaining events, including those at the same time. Calling `stop()` again is harmless. After the run ends, you can still inspect the model, but `run_for()` and `run_until()` raise `RuntimeError`. Scheduling an event or starting an action raises as well, since it would never run.

Reaching the time limit of `run_for()` or `run_until()` pauses the run. Only `stop()` sends `RUN_ENDED`, so call it when you're finished to record the final state if it's due under its schedule.

- Ref: [PR #4905](https://github.com/mesa/mesa/pull/4905)

### A running model can't be run again
Calling `run_for()`, `run_until()` or `step()` on a model that is already running now raises a `RuntimeError`. This happens when you call them in `step()` itself, in a method of an agent, in a scheduled event, or in a handler of a signal. The two runs used to share one event list and one clock, so events could run late or not at all, and time could go backwards.

To let something happen later, schedule an event instead.

```python
# Old
class MyModel(Model):
    def step(self):
        self.start_treatment()
        self.run_for(2)
        self.end_treatment()

# New
class MyModel(Model):
    def step(self):
        self.start_treatment()
        self.schedule_event(self.end_treatment, after=2)
```

- Ref: [PR #5029](https://github.com/mesa/mesa/pull/5029)

### Any sized sequence is spread across agents
`create_agents()` and `AgentSet.set()` used to spread only `list`, `tuple`, `numpy.ndarray` and `pandas.Series`, and broadcast everything else as one shared value. Any sized, ordered sequence is now spread, which adds `range`, `collections.deque`, `array.array` and `pandas.Index`. The length check applies to all of them, so a mismatch raises instead of silently broadcasting.

```python
# Old
MyAgent.create_agents(model, n, wealth=range(n))   # every agent got the same range object
MyAgent.create_agents(model, 4, wealth=range(3))   # silently broadcast, no error

# New
MyAgent.create_agents(model, n, wealth=range(n))   # agent i gets i
MyAgent.create_agents(model, 4, wealth=range(3))   # ValueError
```

Strings, bytes, `collections.UserString`, `dict` and every `collections.abc.Set` are still broadcast, so sharing a group with every agent -- a `set`, an `AgentSet`, a team of neighbours -- is unchanged. If you were relying on a `range` or a `deque` being broadcast as a single value, wrap it: `wealth=[my_range] * n`, or pass it as a scalar the agent stores itself.

- Ref: [PR #3956](https://github.com/mesa/mesa/pull/3956)

### `batch_run` removed
`mesa.batch_run` no longer exists. Parameter sweeps go through `Scenario` + `RunConfiguration` + `run_scenarios()` in `mesa.scenarios` and `mesa.experimental.scenarios`. This isn't a drop-in replacement — it separates *what varies between runs* (`Scenario`) from *how a single run is executed and what's extracted* (`RunConfiguration`), and returns a queryable `Store` rather than a single DataFrame.

```python
# Old
from mesa.batchrunner import batch_run

results = pd.DataFrame(batch_run(
    MyModel,
    parameters={"n_agents": [10, 20, 30]},
    iterations=5,
    max_steps=100,
))

# New
from mesa.experimental.scenarios import RunConfiguration, run_scenarios
from mesa.scenarios import Scenario

scenarios = Scenario.from_dataframe(param_df, replications=5)  # one row per n_agents value
config = RunConfiguration(MyModel, until=100)
store = run_scenarios(scenarios, config)
```

Use `to_pandas` to get an output of all runs in one DataFrame, with the ids and parameters of each run as extra columns. `to_arrow` gives the same as an Arrow table, and `retrieve_output` gives the output of one run.

```python
df = store.to_pandas("model_data")
df.groupby("n_agents")["gini"].mean()
```

The output of a run consists of the datasets of its `Recorder`, which `RunConfiguration` expects as `model.data_recorder`. Every run keeps its own types. In the combined table, whole numbers and decimals become decimals, and a column without any value fits every type. Text and numbers in the same column raise a `TypeError`. To return something else, override `extract_output`. It returns a dict of Arrow tables.

```python
import pyarrow as pa


class PeakConfiguration(RunConfiguration):
    def extract_output(self, model):
        infected = model.data_recorder.datasets["model_data"].to_pandas()["infected"]
        return {"peak": pa.table({"peak": [infected.max()]})}
```

A run that fails doesn't stop the sweep. You get a warning at the end, and `store.failed()` tells you what went wrong. Use `max_failures` to stop earlier, after a number of failed runs or a fraction of all runs. `run_scenarios` then raises a `TooManyFailuresException` and doesn't return its store. Create the store yourself if you want to keep the results in that case, or when you interrupt a sweep.

```python
from mesa.experimental.scenarios import InMemoryStore, TooManyFailuresException

store = InMemoryStore()
try:
    run_scenarios(scenarios, config, store=store, max_failures=3)
except TooManyFailuresException:
    print(store.failed())
```

Use `resume_scenarios` to continue a sweep that stopped early. It does the runs that are missing, and also repeats runs that failed because the executor broke or because their results couldn't be written. Use `retry` to choose which failures are repeated. You get a warning if runs that failed before were not repeated. The configuration has to be the same as before.

```python
from mesa.experimental.scenarios import DiskStore, FailureOrigin, resume_scenarios
from mesa.scenarios import Scenario

with DiskStore.from_directory("results", Scenario) as store:
    resume_scenarios(config, store)
    # or, after fixing a bug in the model
    resume_scenarios(config, store, retry=FailureOrigin)
```

See the [`mesa.experimental.scenarios`](apis/experimental) API docs before porting a large sweep — `Store` supports distributed execution and partial-failure handling that `batch_run` didn't have. When persisting to disk with `DiskStore`, use a `ProcessPoolExecutor` or run sequentially: thread-backed executors (`ThreadPoolExecutor`) can silently corrupt the output. On a cluster, pass an `mpi4py.futures.MPIPoolExecutor` (launched e.g. with `mpiexec -n 8 python -m mpi4py.futures script.py`) together with a `DiskStore` whose directory is on a filesystem that every rank can reach; workers write their own output and only small references travel back to rank 0. Pairing an MPI executor with the default in-memory store works but warns, because every outcome is then pickled through MPI to rank 0. Pass `durability="fsync"` to `DiskStore` if node crashes are a concern or the filesystem is NFS-style. Use the store as a context manager (`with DiskStore("results") as store:`), or call `store.close()`, so its files are closed when the sweep is done.

- Ref: [PR #3325](https://github.com/mesa/mesa/pull/3325), background in [Issue #3134](https://github.com/mesa/mesa/issues/3134)

### `mesa.space` removed
The legacy `mesa.space` module and `agent.pos` are gone. Use `mesa.discrete_space` for grid and network models.

```python
# Old
from mesa.space import SingleGrid

grid = SingleGrid(width, height, torus=True)

# New
from mesa.discrete_space import OrthogonalMooreGrid

grid = OrthogonalMooreGrid((width, height), torus=True, capacity=1, random=model.random)
```

Set `capacity=1` to preserve the single-agent-per-cell constraint of
`SingleGrid`. By default, `OrthogonalMooreGrid` has unlimited cell
capacity (`capacity=None`), like `MultiGrid`.

Agents on a grid or network subclass `CellAgent`. Setting `cell` on a plain `Agent` doesn't raise, but doesn't place it either. An agent moves by setting its `cell`, and you ask a cell for its neighborhood:

```python
# Old
class Walker(Agent):
    def step(self):
        options = self.model.grid.get_neighborhood(self.pos, moore=True)
        self.model.grid.move_agent(self, self.random.choice(options))

# New
class Walker(CellAgent):
    def step(self):
        self.cell = self.cell.neighborhood.select_random_cell()
```

| Old | New |
| --- | --- |
| `agent.pos` | `agent.cell.coordinate` |
| `grid.place_agent(agent, pos)`, `grid.move_agent(agent, pos)` | `agent.cell = grid[pos]` |
| `grid.move_to_empty(agent)` | `agent.cell = grid.select_random_empty_cell()` |
| `grid.remove_agent(agent)` | `agent.cell = None` |
| `grid.remove_agent(agent)` and `agent.remove()` | `agent.remove()` |
| `grid.get_neighbors(pos, moore=True, include_center=True, radius=2)` | `grid[pos].get_neighborhood(radius=2, include_center=True).agents` |
| `grid.get_neighborhood(pos, moore=True, radius=2)` | `grid[pos].get_neighborhood(radius=2)`, which holds cells instead of coordinates |
| `grid.get_cell_list_contents([pos])` | `grid[pos].agents` |
| `grid.is_cell_empty(pos)` | `grid[pos].is_empty` |
| `grid.exists_empty_cells()` | `len(grid.empties) > 0` |
| `for content, pos in grid.coord_iter()` | `for cell in grid.all_cells`, with `cell.agents` and `cell.coordinate` |

The grid class now decides who is a neighbor, instead of the `moore` argument: use `OrthogonalVonNeumannGrid` where you passed `moore=False`.

`HexSingleGrid` and `HexMultiGrid` become `HexGrid`, but the neighbors change. The old grids shifted every other column, and `HexGrid` shifts every other row, so a cell with the same coordinates has different neighbors. To keep the old neighborhoods, swap x and y: create `HexGrid((height, width))` and use `grid[y, x]`.

Networks migrate the same way — `NetworkGrid` becomes `discrete_space.Network`, and placing an agent becomes assigning its `cell` rather than calling a `place_agent` method:

```python
# Old
from mesa.space import NetworkGrid

grid = NetworkGrid(some_networkx_graph)
grid.place_agent(agent, node_id)

# New
from mesa.discrete_space import Network

grid = Network(some_networkx_graph, random=model.random)
agent.cell = grid[node_id]
```

`NetworkGrid` used your own graph, so you could change that graph during a run. `Network` [makes a copy](#a-network-keeps-its-own-copy-of-the-graph), so change the network instead:

| Old | New |
| --- | --- |
| `graph.add_node(n)` | `grid.add_cell(NetworkCell(n, position=(x, y)))` |
| `graph.remove_node(n)` | `grid.remove_cell(grid[n])` |
| `graph.add_edge(u, v)` | `grid.add_connection(grid[u], grid[v])` |
| `graph.remove_edge(u, v)` | `grid.remove_connection(grid[u], grid[v])` |

`ContinuousSpace` moved to `mesa.experimental.continuous_space` and is still experimental. Agents subclass `ContinuousSpaceAgent`, get their position when they are created, and move by setting it:

```python
# Old
from mesa import Agent
from mesa.space import ContinuousSpace

class Bird(Agent):
    def step(self):
        space = self.model.space
        neighbors = space.get_neighbors(self.pos, radius=5, include_center=False)
        space.move_agent(self, (self.pos[0] + 1, self.pos[1]))

space = ContinuousSpace(x_max=100, y_max=50, torus=True)
bird = Bird(model)
space.place_agent(bird, (10, 20))

# New
from mesa.experimental.continuous_space import ContinuousSpace, ContinuousSpaceAgent

class Bird(ContinuousSpaceAgent):
    def step(self):
        neighbors, distances = self.get_neighbors_in_radius(5)
        self.position += (1, 0)

space = ContinuousSpace([[0, 100], [0, 50]], torus=True, random=model.random)
bird = Bird(space=space, model=model, position=(10, 20))
```

| Old | New |
| --- | --- |
| `ContinuousSpace(x_max, y_max, torus, x_min, y_min)` | `ContinuousSpace([[x_min, x_max], [y_min, y_max]], torus=torus, random=model.random)` |
| `space.get_neighbors(pos, radius)` | `space.get_agents_in_radius(pos, radius)`, which returns the agents and their distances |
| `space.get_distance(a.pos, b.pos)` | `space.calculate_distances(a.position, [b])`, which returns the agents and their distances |
| `space.get_heading(a.pos, b.pos)` | `space.calculate_difference_vector(a.position, [b])`, with one row per agent |
| `space.remove_agent(agent)` | `agent.remove()`, which also removes the agent from the model |
| `space.torus_adj(pos)` | `space.torus_correct(pos)` |
| `space.out_of_bounds(pos)` | `not space.in_bounds(np.asarray(pos))`, where the upper bounds now count as inside |

With `include_center=False`, the old space also left out other agents at exactly the same position. `get_neighbors_in_radius` only leaves out the agent itself.

- Ref: [PR #3337](https://github.com/mesa/mesa/pull/3337)

### `PropertyLayer` and `HasPropertyLayers` removed
The standalone `PropertyLayer` class and `HasPropertyLayers` mixin are gone. Discrete spaces expose property layers directly as NumPy arrays, and cells expose them as attributes.

```python
# Old
from mesa.space import PropertyLayer

layer = PropertyLayer("sugar", grid.width, grid.height, default_value=0)
grid.add_property_layer(layer)
grid.properties["sugar"].data[x, y] = 10

# New
grid.create_property_layer("sugar", default_value=0)
grid.sugar[x, y] = 10  # equivalently: grid.property_layers["sugar"][x, y] = 10
```

To make a layer from an array, pass the array to the space. The layer is a copy, like with `PropertyLayer.from_data`.

```python
# Old
grid.add_property_layer(PropertyLayer.from_data("sugar", sugar_map))

# New
grid.add_property_layer("sugar", sugar_map)
```

To give the cells new values, use `grid.sugar[:] = new_array`. `grid.sugar = new_array` now raises an `AttributeError`, because the cells would keep using the old array.

- Ref: [PR #3340](https://github.com/mesa/mesa/pull/3340), [PR #3432](https://github.com/mesa/mesa/pull/3432)

### `NetworkSpaceDrawer` no longer takes `layout_alg` and `layout_kwargs`
`NetworkSpaceDrawer` no longer computes a layout. It draws each cell at its `position`, so choose the layout on the network instead. The default layout of `Network` is now `nx.circular_layout` instead of an unseeded spring layout, which also changes `cell.position` and `network.find_nearest_cell`. The example below draws the network as Mesa 3.5 did by default.

```python
# Old
drawer = NetworkSpaceDrawer(space, layout_alg=nx.spring_layout, layout_kwargs={"seed": 0})

# New
space = Network(graph, layout=lambda g: nx.spring_layout(g, seed=0), random=model.random)
```

- Ref: [PR #3345](https://github.com/mesa/mesa/pull/3345), [PR #3355](https://github.com/mesa/mesa/pull/3355), [#4440](https://github.com/mesa/mesa/issues/4440)

### Grid lines use the same arguments in both backends
`setup_structure` now takes `color`, `linestyle`, `linewidth` and `alpha` for orthogonal, hexagonal and Voronoi grids with both the `matplotlib` and the `altair` backend. They have Matplotlib's meaning, so `linewidth` is in points. The Altair-only names `grid_color`, `grid_dash`, `grid_width` and `grid_opacity` still work, but give a `FutureWarning`.

```python
# Old
renderer.setup_structure(grid_color="black", grid_dash=[6, 2], grid_opacity=0.3)

# New
renderer.setup_structure(color="black", linestyle="--", alpha=0.3)
```

### Nodes and edges of a network use the same arguments in both backends
`node_kwargs` now takes `color`, `size` and `alpha`, and `edge_kwargs` takes `color`, `linewidth`, `linestyle` and `alpha`, with both the `matplotlib` and the `altair` backend. The names of networkx and Vega still work with their own backend.

They have Matplotlib's meaning, so `size` is an area in points squared, as for agents. With Altair it was in pixels squared, so nodes with a `size` are now drawn about 1.9 times as large. Multiply the `size` by 0.52 to keep them as they were:

```python
# Old
renderer.setup_structure(node_kwargs={"size": 100})

# New, with the same size in Altair
renderer.setup_structure(node_kwargs={"size": 52})
```

- Ref: [PR #4994](https://github.com/mesa/mesa/pull/4994)

### `propertylayer` is now `property_layer` in `SpaceRenderer`
`setup_propertylayer` and `draw_propertylayer` are renamed to `setup_property_layer` and `draw_property_layer`, and the `propertylayer_portrayal` argument of `render` to `property_layer_portrayal`.

```python
# Old
renderer.setup_propertylayer(portrayal).draw_propertylayer()

# New
renderer.setup_property_layer(portrayal).draw_property_layer()
```

- Ref: [PR #3340](https://github.com/mesa/mesa/pull/3340)

### Legacy space drawing API removed
The space drawing API from before Mesa 3.3 is gone; draw spaces with `SpaceRenderer` instead. This removes `make_space_component`, `make_mpl_space_component`, `make_altair_space`, `SpaceMatplotlib`, `SpaceAltair`, the `make_space_matplotlib` and `make_space_altair` aliases, and the `mesa.visualization.mpl_space_drawing` module (`draw_space` and the per-space helpers such as `draw_orthogonal_grid`). From Mesa 3.5.3, the 3.5 series warns when you use them.

```python
# Old
from mesa.visualization import SolaraViz, make_space_component

SolaraViz(model, components=[make_space_component(agent_portrayal)])

# New
from mesa.visualization import SolaraViz, SpaceRenderer

renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(agent_portrayal).render()
SolaraViz(model, renderer)
```

To draw a space outside of `SolaraViz`, for example for a figure in a paper, render it and use its canvas, a Matplotlib `Axes` or an Altair chart depending on the backend:

```python
# Old
from mesa.visualization import draw_space

draw_space(model.grid, agent_portrayal, ax=ax)

# New
renderer = SpaceRenderer(model).setup_agents(agent_portrayal).render()
ax = renderer.canvas
```

`SolaraViz(model, components="default")` still works and now draws the space with an Altair `SpaceRenderer`.

- Ref: [PR #4064](https://github.com/mesa/mesa/pull/4064) (deprecation in 3.5.3)

Install with `pip install -U "mesa[rec]"` — this resolves to the latest stable Mesa 3.x release (3.5.0 and its patch releases), not the 4.0 pre-release described in the preceding section.

## Mesa 3.5.0
### Event scheduling and time advancement
Mesa 3.5 introduces public methods for event scheduling and time advancement directly on `Model`, replacing the need for `Simulator` classes.

#### Time-based advancement replaces step loops
```python
# Old
for _ in range(10):
    model.step()

# New
model.run_for(10)    # Functionally equivalent for standard ABMs
model.run_until(10)  # You can now also run until a specific time
```
`run_for(1)` produces identical results to `step()` for traditional models.

#### One-off event scheduling

```python
# Schedule a single event at or after a specific time
model.schedule_event(callback, at=50.0)    # Absolute time
model.schedule_event(callback, after=5.0)  # Relative time

# Cancel if needed
event = model.schedule_event(callback, at=100.0)
event.cancel()
```

#### Recurring event scheduling
```python
from mesa.time import Schedule

# Schedule an event every 10 time units
model.schedule_recurring(func, schedule=10)  # By default, starting after 1 interval (t=10 in this case)
model.schedule_recurring(func, schedule=Schedule(interval=10, start=0))  # Start immediately or at any other time

# Save the generator and cancel it when needed
gen = model.schedule_recurring(func, schedule=5.0)
gen.cancel()

# Limit executions
model.schedule_recurring(func, schedule=Schedule(interval=1.0, count=10))
```

#### Replacing Simulator classes
The experimental Simulator classes are now also deprecated.
```python
# Old - ABMSimulator
from mesa.experimental.devs.simulator import ABMSimulator
simulator = ABMSimulator()
simulator.setup(model)
simulator.run_for(100)

# New
model.run_for(100)
```

```python
# Old - DEVSimulator
from mesa.experimental.devs.simulator import DEVSimulator
simulator = DEVSimulator()
simulator.setup(model)
simulator.schedule_event_absolute(callback, time=10.5)
simulator.run_for(50)

# New
model.schedule_event(callback, at=10.5)
model.run_for(50)
```

Mesa 3.5 doesn't introduce any breaking changes. Mesa 4 will clean up many deprecated components and thus will break unmodified models.

* Ref: [Discussion #2921](https://github.com/mesa/mesa/discussions/2921), [PR #3266](https://github.com/projectmesa/mesa/pull/3266)

### AgentSet sequence behavior
Mesa 3.5 deprecated indexing and slicing an `AgentSet`, and added `to_list()` to use instead. Mesa 4.0 [reverses this](#agentset-to-list-removed-and-indexing-stays), so you don't need to change code that uses an index.

- Ref: [PR #3208](https://github.com/mesa/mesa/pull/3208)

## Mesa 3.4.0

### batch run
`batch_run` has been updated to offer explicit control over the random seeds that are used to run multiple replications of a given experiment. For this a new keyword argument, `rng` has been added and `iterations` will issue a `DeprecationWarning`. The new `rng` keyword argument takes a valid value for seeding or a list of valid values. If you want to run multiple iterations/replications of a given experiment, you need to pass the required seeds explicitly.

Below is a simple example of the new recommended usage of `batch_run`. Note how we first create 5 random integers which we then use as seed values for the new `rng` keyword argument.

```python
import numpy as np
import sys

# let's create 5 random integers
rng = np.random.default_rng(42)
rng_values = rng.integers(0, sys.maxsize, size=(5,))

results = mesa.batch_run(
    MoneyModel,
    parameters=params,
    rng=rng_values.tolist(), # we pass the 5 seed values to rng
    max_steps=100,
    number_processes=1,
    data_collection_period=1,
    display_progress=True,
)
```

## Mesa 3.3.0

Mesa 3.3.0 is a visualization upgrade introducing a new and improved API, full support for both `altair` and `matplotlib` backends, and resolving several recurring issues from previous versions.
For full details on how to visualize your model, refer to the [Mesa Documentation](https://mesa.readthedocs.io/latest/tutorials/6_visualization_basic.html).


_This guide is a work in progress. The development of it is tracked in [Issue #2233](https://github.com/mesa/mesa/issues/2233)._


### Defining Portrayal Components
Previously, `agent_portrayal` returned a dictionary. Now, it returns an instance of a dedicated portrayal component called `AgentPortrayalStyle`.

```python
# Old
def agent_portrayal(agent):
    return {
        "color": "white" if agent.state == 0 else "black",
        "marker": "s",
        "size": "30"
    }

# New
def agent_portrayal(agent):
    return AgentPortrayalStyle(
        color="white" if agent.state == 0 else "black",
        marker="s",
        size=30,
    )
```

Similarly, `propertylayer_portrayal` has moved from a dictionary-based interface to a function-based one, following the same pattern as `agent_portrayal`. It now returns a `PropertyLayerStyle` instance instead of a dictionary.

```python
# Old
propertylayer_portrayal = {
    "sugar": {
        "colormap": "pastel1",
        "alpha": 0.75,
        "colorbar": True,
        "vmin": 0,
        "vmax": 10,
    }
}

# New
def propertylayer_portrayal(layer):
    if layer.name == "sugar":
        return PropertyLayerStyle(
            color="pastel1", alpha=0.75, colorbar=True, vmin=0, vmax=10
        )
```

* Ref: [PR #2786](https://github.com/mesa/mesa/pull/2786)

### Passing portrayal arguments to draw methods
Passing portrayal arguments directly to `draw_agents()` and `draw_propertylayer()` is deprecated. Use the `setup_agents()` and `setup_propertylayer()` methods before calling the draw methods.

```python
# Old
renderer.draw_agents(agent_portrayal=agent_portrayal)
renderer.draw_propertylayer(propertylayer_portrayal)

# New
renderer.setup_agents(agent_portrayal).draw_agents()
renderer.setup_propertylayer(propertylayer_portrayal).draw_propertylayer()
```

This change allows for better method chaining and separates the configuration phase from the rendering phase.

* Ref: [PR #2893](https://github.com/mesa/mesa/pull/2893)

### Default Space Visualization
While the visualization methods from Mesa versions before 3.3.0 still work, version 3.3.0 introduces `SpaceRenderer`, which changes how space visualizations are rendered. Check out the updated [Mesa documentation](https://mesa.readthedocs.io/latest/tutorials/8_visualization_rendering_with_space_renderer.html) for guidance on upgrading your model’s visualization using `SpaceRenderer`.

A basic example of how `SpaceRenderer` works:

```python
# Old
from mesa.visualization import SolaraViz, make_space_component

SolaraViz(model, components=[make_space_component(agent_portrayal)])

# New
from mesa.visualization import SolaraViz, SpaceRenderer

renderer = SpaceRenderer(model, backend="matplotlib").render(
    agent_portrayal=agent_portrayal,
    ...
)

SolaraViz(
    model,
    renderer,
    components=[],
    ...
)
```

* Ref: [PR #2803](https://github.com/mesa/mesa/pull/2803), [PR #2810](https://github.com/mesa/mesa/pull/2810)

### Page Tab View

Version 3.3.0 adds support for defining pages for different plot components. Learn more in the [Mesa documentation](https://mesa.readthedocs.io/latest/tutorials/6_visualization_rendering_with_space_renderer.html).

In short, you can define multiple pages using the following syntax:

```python
from mesa.visualization import SolaraViz, make_plot_component

SolaraViz(
    model,
    components=[
        make_plot_component("foo", page=1),
        make_plot_component("bar", "baz", page=2),
    ],
)
```

* Ref: [PR #2827](https://github.com/mesa/mesa/pull/2827)


## Mesa 3.0
Mesa 3.0 introduces significant changes to core functionalities, including agent and model initialization, scheduling, and visualization. The guide below outlines these changes and provides instructions for migrating your existing Mesa projects to version 3.0.


### Upgrade strategy
We recommend the following upgrade strategy:
- Update to the latest Mesa 2.x release (`mesa<3`).
- Update to the latest Mesa 3.0.x release (`mesa<3.1`).
- Update to the latest Mesa 3.x release (`mesa<4`).

With each update, resolve all errors and warnings, before updating to the next one.


### Reserved and private variables
<!-- TODO: Update this section based on https://github.com/mesa/mesa/discussions/2230 -->

#### Reserved variables
Currently, we have reserved the following variables:
  - Model: `agents`, `current_id`, `random`, `steps`, `time`.
  - Agent: `unique_id`, `model`.

Reserved names are managed by Mesa and should not be used for custom state; this does not make every listed attribute immutable.

- `model.agents` can be read, but assigning to it raises an `AttributeError` (see [AgentSet and `Model.agents`](#agentset-and-modelagents)).
- Don't add or remove agents through `model.agents`. It is Mesa's own record of the agents; removing an agent from it does not deregister the agent and leaves the model internally inconsistent. Create agents with `Agent(model)` (or your agent subclass) and remove them with `agent.remove()`.

#### Private variables
Any variables starting with an underscore (`_`) are considered private and for Mesa's internal use. We might use any of those. Modifying or overwriting any private variable is at your own risk.

- Ref: [Discussion #2230](https://github.com/mesa/mesa/discussions/2230), [PR #2225](https://github.com/mesa/mesa/pull/2225)


### Removal of `mesa.flat` namespace
The `mesa.flat` namespace is removed. Use the full namespace for your imports.

- Ref: [PR #2091](https://github.com/mesa/mesa/pull/2091)


### Mandatory Model initialization with `super().__init__()`
In Mesa 3.0, it is now mandatory to call `super().__init__()` when initializing your model class. This ensures that all necessary Mesa model variables are correctly set up and agents are properly added to the model. If you want to control the seed of the random number generator, you have to pass this as a keyword argument to super as shown below.

Make sure all your model classes explicitly call `super().__init__()` in their `__init__` method:

```python
class MyModel(mesa.Model):
    def __init__(self, some_arg_I_need, seed=None, some_kwarg_I_need=True):
        super().__init__(seed=seed)  # Calling super is now required, passing seed is highly recommended
        # Your model initialization code here
        # this code uses some_arg_I_need and my_init_kwarg
```

This change ensures that all Mesa models are properly initialized, which is crucial for:
- Correctly adding agents to the model
- Setting up other essential Mesa model variables
- Maintaining consistency across all models

If you forget to call `super().__init__()`, you'll now see this error:

```
RuntimeError: The Mesa Model class was not initialized. You must explicitly initialize the Model by calling super().__init__() on initialization.
```

- Ref: [PR #2218](https://github.com/mesa/mesa/pull/2218), [PR #1928](https://github.com/mesa/mesa/pull/1928), Mesa-examples [PR #83](https://github.com/mesa/mesa-examples/pull/83)


### Automatic assignment of `unique_id` to Agents
In Mesa 3.0, `unique_id` for agents is now automatically assigned, simplifying agent creation and ensuring unique IDs across all agents in a model.

1. Remove `unique_id` from agent initialization:
   ```python
   # Old
   agent = MyAgent(unique_id=unique_id, model=self, ...)
   agent = MyAgent(unique_id, self, ...)
   agent = MyAgent(self.next_id(), self, ...)

   # New
   agent = MyAgent(model=self, ...)
   agent = MyAgent(self, ...)
   ```

2. Remove `unique_id` from Agent super() call:
   ```python
   # Old
   class MyAgent(Agent):
       def __init__(self, unique_id, model, ...):
           super().__init__(unique_id, model)

   # New
   class MyAgent(Agent):
       def __init__(self, model, ...):
           super().__init__(model)
   ```

3. Important notes:
   - `unique_id` is now automatically assigned relative to a Model instance and starts from 1
   - `Model.next_id()` is removed
   - If you previously used custom `unique_id` values, store that information in a separate attribute

- Ref: [PR #2226](https://github.com/mesa/mesa/pull/2226), [PR #2260](https://github.com/mesa/mesa/pull/2260), Mesa-examples [PR #194](https://github.com/mesa/mesa-examples/pull/194), [Issue #2213](https://github.com/mesa/mesa/issues/2213)


### AgentSet and `Model.agents`
In Mesa 3.0, the Model class internally manages agents using several data structures:

- `self._agents`: A dictionary containing hard references to all agents, indexed by their `unique_id`.
- `self._agents_by_type`: A dictionary of AgentSets, organizing agents by their type.
- `self._all_agents`: An AgentSet containing all agents in the model.

These internal structures are used to efficiently manage and access agents. Users should interact with agents through the public `model.agents` property, which returns the `self._all_agents` AgentSet.

#### `Model.agents`
- Attempting to set `model.agents` now raises an `AttributeError` instead of a warning. This attribute is reserved for internal use by Mesa.
- If you were previously setting `model.agents` in your code, you must update it to use a different attribute name for custom agent storage.

For example, replace:
```python
model.agents = my_custom_agents
```

With:
```python
model.custom_agents = my_custom_agents
```


### Time and schedulers
<!-- TODO general explanation-->

#### Automatic increase of the `steps` counter
The `steps` counter is now automatically increased. With each call to `Model.steps()` it's increased by 1, at the beginning of the step.

You can access it by `Model.steps`, and it's internally in the datacollector, batchrunner and the visualisation.

- Ref: [PR #2223](https://github.com/mesa/mesa/pull/2223), Mesa-examples [PR #161](https://github.com/mesa/mesa-examples/pull/161)

#### Removal of `Model._time` and rename `._steps`
- `Model._time` is removed. You can define your own time variable if needed.
- `Model._steps` steps is renamed to `Model.steps`.

#### Removal of `Model._advance_time()`
- The `Model._advance_time()` method is removed. This now happens automatically.

#### Replacing Schedulers with AgentSet features
The whole Time module in Mesa is deprecated and will be removed in Mesa 3.1. All schedulers should be replaced with AgentSet features and the internal `Model.steps` counter. This allows much more flexibility in how to activate Agents and makes it explicit what's done exactly.

Here's how to replace each scheduler:

##### BaseScheduler
Replace:
```python
self.schedule = BaseScheduler(self)
self.schedule.step()
```
With:
```python
self.agents.do("step")
```

##### RandomActivation
Replace:
```python
self.schedule = RandomActivation(self)
self.schedule.step()
```
With:
```python
self.agents.shuffle_do("step")
```

##### SimultaneousActivation
Replace:
```python
self.schedule = SimultaneousActivation(self)
self.schedule.step()
```
With:
```python
self.agents.do("step")
self.agents.do("advance")
```

##### StagedActivation
Replace:
```python
self.schedule = StagedActivation(self, ["stage1", "stage2", "stage3"])
self.schedule.step()
```
With:
```python
for stage in ["stage1", "stage2", "stage3"]:
    self.agents.do(stage)
```

If you were using the `shuffle` and/or `shuffle_between_stages` options:
```python
stages = ["stage1", "stage2", "stage3"]
if shuffle:
    self.random.shuffle(stages)
for stage in stages:
    if shuffle_between_stages:
        self.agents.shuffle_do(stage)
    else:
        self.agents.do(stage)
```

##### RandomActivationByType
Replace:
```python
self.schedule = RandomActivationByType(self)
self.schedule.step()
```
With:
```python
for agent_class in list(self.agents_by_type):
    self.agents_by_type[agent_class].shuffle_do("step")
```

###### Replacing `step_type`
The `RandomActivationByType` scheduler had a `step_type` method that allowed stepping only agents of a specific type. To replicate this behavior using AgentSet:

Replace:
```python
self.schedule.step_type(AgentType)
```

With:
```python
self.agents_by_type[AgentType].shuffle_do("step")
```

##### General Notes

1. The `Model.steps` counter is now automatically incremented. You don't need to manage it manually.
2. If you were using `self.schedule.agents`, replace it with `self.agents`.
3. If you were using `self.schedule.get_agent_count()`, replace it with `len(self.agents)`.
4. If you were using `self.schedule.agents_by_type`, replace it with `self.agents_by_type`.
5. Agents are now automatically added to or removed from the model's `AgentSet` (`model.agents`) when they are created or deleted, eliminating the need to manually call `self.schedule.add()` or `self.schedule.remove()`.
   - However, you still need to explicitly remove the Agent itself by using `Agent.remove()`. Typically, this means:
     - Replace `self.schedule.remove(agent)` with `agent.remove()` in the Model.
     - Replace `self.model.schedule.remove(self)` with `self.remove()` within the Agent.

From now on you're now not bound by 5 distinct schedulers, but can mix and match any combination of AgentSet methods (`do`, `shuffle`, `select`, etc.) to get the desired Agent activation.

Ref: Original discussion [#1912](https://github.com/mesa/mesa/discussions/1912), decision discussion [#2231](https://github.com/mesa/mesa/discussions/2231), example updates [#183](https://github.com/mesa/mesa-examples/pull/183) and [#201](https://github.com/mesa/mesa-examples/pull/201), PR [#2306](https://github.com/mesa/mesa/pull/2306)

### Visualisation

Mesa has adopted a new API for our frontend. If you already migrated to the experimental new SolaraViz you can still use
the import from mesa.experimental. Otherwise here is a list of things you need to change.

> **Note:** SolaraViz is experimental and still in active development for Mesa 3.0. While we attempt to minimize them, there might be API breaking changes between Mesa 3.0 and 3.1. There won't be breaking changes between Mesa 3.0.x patch releases.

#### Model Initialization

Previously SolaraViz was initialized by providing a `model_cls` and a `model_params`. This has changed to expect a model instance `model`. You can still provide (user-settable) `model_params`, but only if users should be able to change them. It is now also possible to pass in a "reactive model" by first calling `model = solara.reactive(model)`. This is useful for notebook environments. It allows you to pass the model to the SolaraViz Module, but continue to use the model. For example calling `model.value.step()` (notice the extra .value) will automatically update the plots. This currently only automatically works for the step method, you can force visualization updates by calling `model.value.force_update()`.

### Model Initialization with Keyword Arguments

With the introduction of SolaraViz in Mesa 3.0, models are now instantiated using `**model_parameters.value`. This means all inputs for initializing a new model must be keyword arguments. Ensure your model's `__init__` method accepts keyword arguments matching the keys in `model_params`.

```python
class MyModel(mesa.Model):
    def __init__(self, n_agents=10, seed=None):
        super().__init__(seed=seed)
        # Initialize the model with N agents
```

#### Default space visualization

Previously we included a default space drawer that you could configure with an `agent_portrayal` function. You now have to explicitly create a space drawer with the `agent_portrayal` function

```python
# old
from mesa.experimental import SolaraViz

SolaraViz(model_cls, model_params, agent_portrayal=agent_portrayal)

# new
from mesa.visualization import SolaraViz, make_space_component

SolaraViz(model, components=[make_space_component(agent_portrayal)])
```

#### Plotting "measures"

"Measure" plots also need to be made explicit here. Previously, measure could either be 1) A function that receives a model and returns a solara component or 2) A string or list of string of variables that are collected by the datacollector and are to be plotted as a line plot. 1) still works, but you can pass that function to "components" directly. 2) needs to explicitly call the `make_plot_component()` function.

```python
# old
from mesa.experimental import SolaraViz


def make_plot(model):
    ...


SolaraViz(model_cls, model_params, measures=[make_plot, "foo", ["bar", "baz"]])

# new
from mesa.visualization import SolaraViz, make_plot_component

SolaraViz(model, components=[make_plot, make_plot_component("foo"), make_plot_component("bar", "baz")])
```

#### Plotting text

To plot model-dependent text the experimental SolaraViz provided a `make_text` function that wraps another functions that receives the model and turns its string return value into a solara text component. Again, this other function can now be passed directly to the new SolaraViz components array. It is okay if your function just returns a string.

```python
# old
from mesa.experimental import SolaraViz, make_text

def show_steps(model):
    return f"Steps: {model.steps}"

SolaraViz(model_cls, model_params, measures=make_text(show_steps))

# new
from mesa.visualisation import SolaraViz

def show_steps(model):
    return f"Steps: {model.steps}"

SolaraViz(model, components=[show_steps])
```

### Other changes
#### Removal of Model.initialize_data_collector
The `initialize_data_collector` in the Model class is removed. In the Model class, replace:

Replace:
```python
self.initialize_data_collector(...)
```

With:
```python
self.datacollector = DataCollector(...)
```

- Ref: [PR #2327](https://github.com/mesa/mesa/pull/2327), Mesa-examples [PR #208](https://github.com/mesa/mesa-examples/pull/208))
