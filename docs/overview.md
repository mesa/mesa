## Overview of the MESA library

Mesa is modular, meaning that its modeling, analysis and visualization components are kept separate but intended to work together. The modules are grouped into three categories:

1. **Modeling:** Classes used to build the models themselves: a model and agent classes, space for them to move around in, and built-in features for managing agents.
2. **Analysis:** Tools to collect data generated from your model, or to run it multiple times with different parameter values.
3. **Visualization:** Classes to create and launch an interactive model visualization, using a browser-based interface.

### Modeling modules

Most models consist of one class to represent the model itself and one or more classes for agents. Mesa provides built-in support for managing agents and their interactions. These are implemented in Mesa's modeling modules:

- [mesa.model](apis/model)
- [mesa.agent](apis/agent)
- [mesa.agentset](apis/agentset)
- [mesa.discrete_space](apis/discrete_space)

The skeleton of a model might look like this:

```python
import mesa
from mesa.discrete_space import CellAgent

class MyAgent(CellAgent):
    def __init__(self, model, age):
        super().__init__(model)
        self.age = age

    def step(self):
        self.age += 1
        print(f"Agent {self.unique_id} now is {self.age} years old")
        # Whatever else the agent does when activated

class MyModel(mesa.Model):
    def __init__(self, n_agents):
        super().__init__()
        self.grid = mesa.discrete_space.OrthogonalMooreGrid((10, 10), torus=True, random=self.random)
        initial_ages = self.rng.integers(0, 80, size=n_agents)
        agents = MyAgent.create_agents(self, n_agents, initial_ages)
        for agent in agents:
            agent.cell = self.grid.all_cells.select_random_cell()

    def step(self):
        self.agents.shuffle_do("step")
```

You can instantiate a model and run it for one step with:

```python
model = MyModel(n_agents=5)
model.run_for(1)
```

### Spaces in Mesa

Mesa provides several types of spaces where agents can exist and interact:

#### Discrete Spaces
Mesa implements discrete spaces through the `mesa.discrete_space` module, using a doubly-linked structure where each cell maintains connections to its neighbors. Available variants include:

1. **Grid-based Spaces:**
   ```python
   # Create a Von Neumann grid (4 neighbors per cell)
   grid = mesa.discrete_space.OrthogonalVonNeumannGrid((width, height), torus=False, random=model.random)

   # Create a Moore grid (8 neighbors per cell)
   grid = mesa.discrete_space.OrthogonalMooreGrid((width, height), torus=True, random=model.random)

   # Create a hexagonal grid
   grid = mesa.discrete_space.HexGrid((width, height), torus=False, random=model.random)
   ```

2. **Network Space:**
   ```python
   # Create a network-based space
   network = mesa.discrete_space.Network(graph, random=model.random)

   cell = network["a"]  # the cell of a node in the graph
   ```

3. **Voronoi Space:**
   ```python
   # Create an irregular tessellation
   mesh = mesa.discrete_space.VoronoiGrid(points, random=model.random)
   ```

#### Changing connections
The connections between cells can change while a model runs, in every discrete space. For example, you can put a wall between two neighboring cells of a grid and take it away later:

```python
grid.remove_connection(grid[3, 4], grid[3, 5])  # agents can't cross here anymore
grid.add_connection(grid[3, 4], grid[3, 5])  # and now they can again
```

A connection goes both ways, so both cells are changed. The exception is a `Network` with a directed graph, where a connection only goes from the first cell to the second. A cell can't be connected to itself.

A `Network` can also add and remove cells while the model runs:

```python
network.add_cell(NetworkCell("new", position=(0.5, 1.0)))
network.add_connection(network["a"], network["new"], weight=2)
network.remove_cell(network["b"])  # an empty cell
```

The network keeps its own copy of the graph, which changes along with the cells and their connections. `network.G` gives you that graph to read or to use with NetworkX, for example `nx.shortest_path(network.G, "a", "new")`. Changing it directly raises an error, except for the attributes of nodes and edges.

> **Note:** A network can change, but it isn't made for changing all the time. Changing a connection or removing a cell clears all neighborhoods with a radius larger than 1, because it can change which cells are within reach of each other. Looking them up again is usually the largest cost, and it grows with the size of the network. Adding or removing a cell also copies every property layer. If cells come and go in every step, consider keeping them in the network and marking the ones that take part with a property layer.

#### Property Layers
All discrete spaces support property layers, which are NumPy arrays with one value per cell. The value of a cell is at `array[cell.layer_index]`, and the cell has it as an attribute:

```python
# Create and use a property layer
grid.create_property_layer("elevation", default_value=10)
high_ground = grid.property_layers["elevation"] > 50
cell = grid[3, 4]
cell.elevation = 60  # the same as grid.elevation[cell.layer_index] = 60
grid.elevation[:] = 0  # gives every cell a new value
```

In a grid and a `VoronoiGrid`, the layer index is the same as the coordinate of the cell. In a `Network`, the coordinate is the node, and the values of a layer are in the order of `network.all_cells`.

A layer holds numbers or booleans, and any other type raises a `TypeError`. For categories, use an `IntEnum`:

```python
class Crop(IntEnum):
    CORN = 0
    POTATOES = 1


grid.create_property_layer("crop", default_value=Crop.CORN, dtype=int)
grid[3, 4].crop = Crop.POTATOES
n_potatoes = (grid.crop == Crop.POTATOES).sum()
```

A cell gives you the number and not the member of the enum. You can compare it with `==`, but not with `is`. Use `Crop(grid[3, 4].crop)` to get the member, for example for its `name`.

When you add a cell to a `Network`, it gets the default value of each property layer. When you remove one, the cells after it move up, so the `layer_index` of a cell can change. In both cases, the network makes new arrays for its layers. An array that you kept from before then no longer belongs to the network, so use `network.elevation` each time instead of storing it:

```python
elevation = network.elevation
network.remove_cell(network["b"])
elevation[:] = 0  # raises a ValueError, because this is the old array
network.elevation[:] = 0  # this changes the cells
```

`SpaceRenderer` can draw the layers of every discrete space. A layer fills the cells of a grid or a `VoronoiGrid`, and colors the nodes of a `Network`.

#### Continuous Space
For models requiring continuous movement:

```python
from mesa.experimental.continuous_space import ContinuousSpace, ContinuousSpaceAgent

# Create a continuous space
space = ContinuousSpace([[0, x_max], [0, y_max]], torus=True, random=model.random)

# Place an agent in the space at specific coordinates
agent = ContinuousSpaceAgent(model, space, position=(x, y))

# Move it
agent.position = (new_x, new_y)
```

> **Note:** The legacy `mesa.space` module (including `MultiGrid`, `SingleGrid`, `ContinuousSpace`, etc.) has been removed. Use `mesa.discrete_space` and `mesa.experimental.continuous_space` instead.

### Time Advancement and Agent Activation

Mesa supports multiple approaches to advancing time and activating agents.

#### Running the model
Use the time advancement methods on `Model` to run your simulation:

```python
model = MyModel(5)
model.run_for(10)     # Run for 10 time units
model.run_until(15)  # Run until absolute time 15
```
By default, the model's `step()` method is scheduled to run every 1.0 time units, so `model.run_for(10)` executes 10 steps.

If your code raises an error during a run, create a new model instead of continuing with this one. The error can leave the model halfway through a change, and Mesa can't undo that. An event that was about to run can also be lost. If that was the next `step()`, time moves on but your agents don't.

#### Agent Activation Patterns
Mesa provides flexible agent activation through the AgentSet API:

```python
# Sequential activation
model.agents.do("step")

# Random activation
model.agents.shuffle_do("step")

# Multi-stage activation
for stage in ["move", "eat", "reproduce"]:
    model.agents.do(stage)

# Activation by agent type
for klass in list(model.agents_by_type):
    model.agents_by_type[klass].do("step")
```

#### Event Scheduling
Mesa supports event-based time progression directly on the `Model`:

```python
# Schedule one-off events
model.schedule_event(some_function, at=25.0)     # At absolute time
model.schedule_event(some_function, after=5.0)   # Relative to now
model.schedule_event(some_function, after=5.0, function_args=[agent])  # With arguments

# Cancel a scheduled event
event = model.schedule_event(callback, at=100.0)
event.cancel()

# Schedule recurring events
from mesa.time import Schedule

model.schedule_recurring(func, schedule=10)                               # Every 10 time units
model.schedule_recurring(func, schedule=Schedule(interval=10, start=0))   # Starting immediately
model.schedule_recurring(func, schedule=Schedule(interval=1.0, count=10)) # Limited to 10 executions

# Pause, resume or cancel a recurring event
gen = model.schedule_recurring(func, schedule=5.0)
gen.pause()   # hold it; resume() continues at now + interval
gen.resume()
gen.cancel()  # end it for good

# Advance time, processing all scheduled events along the way
model.run_for(50)
model.run_until(100.0)
```

This enables pure event-driven models, hybrid approaches combining agent-based steps with scheduled events, and everything in between.

### AgentSet and model.agents
`model.agents` and the AgentSet class are central in managing and activating agents.

#### model.agents
`model.agents` is an AgentSet containing all agents in the model. It's automatically updated when agents are added or removed:

```python
# Get total number of agents
num_agents = len(model.agents)

# Iterate over all agents
for agent in model.agents:
    print(agent.unique_id)
```

#### Removing agents
Three things decide whether a removed agent is really gone:

1. **The agent itself.** `agent.remove()` deregisters the agent from the model: it leaves `model.agents`, `model.agents_by_type`, and its cell or position. It does not touch any other reference to the agent.
2. **Weak-reference AgentSets.** An AgentSet you created yourself, such as the one `create_agents` returns or the result of `select`, holds [weak references](https://docs.python.org/3/library/weakref.html) to its agents. It drops an agent only once Python has freed it, not when `remove()` is called.
3. **Strong references.** Python frees an object as soon as nothing refers to it anymore. Any strong (normal) reference, whether an attribute on another agent, an entry in a list or dict, or any other variable in your model, keeps the agent alive and prevents it from leaving the weak AgentSets. Objects that only refer to each other, such as two agents that are each other's partner, are freed later when the [garbage collector](https://docs.python.org/3/library/gc.html) runs.

So `agent.remove()` alone is not always enough. As long as something in your model still refers to the removed agent, it stays alive and stays in every AgentSet you created yourself. When you call `do` or `shuffle_do` on those sets, the removed agent is still called. If the agent is part of a reference cycle, when it disappears depends on when the garbage collector runs, so the same seed can give different results. Clean up the references to an agent when you remove it, for example in its `remove` method:

```python
class Cow(Agent):
    def remove(self):
        if self.partner is not None:
            self.partner.partner = None
        self.model.herd.discard(self)
        super().remove()
```

#### AgentSet Features
AgentSet offers several methods for efficient agent management:

1. **Selecting**: Filter agents based on criteria.
   ```python
   high_energy_agents = model.agents.select(lambda a: a.energy > 50)
   ```
2. **Shuffling and Sorting**: Randomize or order agents.
   ```python
   shuffled_agents = model.agents.shuffle()
   sorted_agents = model.agents.sort(key="energy", ascending=False)
   ```
3. **Applying methods**: Execute methods on all agents.
   ```python
   model.agents.do("step")
   model.agents.shuffle_do("move")  # Shuffle then apply method
   ```
4. **Aggregating**: Compute aggregate values across agents.
   ```python
   avg_energy = model.agents.agg("energy", func=np.mean)
   ```
5. **Grouping**: Group agents by attributes.
   ```python
   grouped_agents = model.agents.groupby("species")

   for _, agent_group in grouped_agents:
      agent_group.shuffle_do("step")
   species_counts = grouped_agents.count()
   mean_age_by_group = grouped_agents.agg("age", np.mean)
   ```
`model.agents` can also be accessed within a model instance using `self.agents`.

These are just some examples of using the AgentSet, there are many more possibilities, see the [AgentSet API docs](apis/agentset).

### Analysis modules

If you're using modeling for research, you'll want a way to collect the data each model run generates. You'll probably also want to run the model multiple times, to see how some output changes with different parameters. Data collection is implemented in the appropriately-named analysis modules:

- [mesa.datacollection](apis/datacollection)


You'd add a data collector to the model like this:

```python
import mesa
import numpy as np

# ...

class MyModel(mesa.Model):
    def __init__(self, n_agents):
        super().__init__()
        # ... (model initialization code)
        self.states.track_model("age", fields="mean_age")
        self.datacollector = mesa.DataCollector(
            model_reporters={"mean_age": "mean_age"},
            agent_reporters={"age": "age"}
        )

    @property
    def mean_age(self):
        return self.agents.agg("age", np.mean)

    def step(self):
        self.agents.shuffle_do("step")
        self.datacollector.collect(self)
```

The data collector will collect the specified model- and agent-level data at each step of the model. After you're done running it, you can extract the data as a [pandas](http://pandas.pydata.org/) DataFrame:

```python
model = MyModel(5)
model.run_for(10)
model_df = model.datacollector.get_model_vars_dataframe()
agent_df = model.datacollector.get_agent_vars_dataframe()
```

### Visualization
Mesa uses a browser-based visualization system called SolaraViz. This allows for interactive, customizable visualizations of your models.

Note: SolaraViz is in active development in Mesa 3.x. While we attempt to minimize them, there might be API breaking changes in minor releases.
> **Note:** SolaraViz instantiates new models using `**model_parameters.value`, so all model inputs must be keyword arguments.

Ensure your model's `__init__` method accepts keyword arguments matching the `model_params` keys.

```python
class MyModel(Model):
    def __init__(self, n_agents=10):
        super().__init__()
        # Initialize the model with N agents
```
The core components for building your own visualizations reside in the [`mesa.visualization`](apis/visualization) namespace.

Here's a basic example of how to set up a visualization:

```python
from mesa.visualization import Slider, SolaraViz, SpaceRenderer, make_plot_component
from mesa.visualization.components import AgentPortrayalStyle


def agent_portrayal(agent):
    return AgentPortrayalStyle(color="blue", size=50)


model_params = {
    "n_agents": Slider(
        label="Number of agents:",
        value=50,
        min=1,
        max=100,
        step=1,
    )
}


def create_model(**params):
    return MyModel(**params)


def create_renderer(model):
    return (
        SpaceRenderer(model, backend="matplotlib")
        .setup_agents(agent_portrayal)
        .render()
    )


page = SolaraViz(
    create_model,
    create_renderer,
    components=[make_plot_component("age")],
    model_params=model_params,
)
page
```

Passing functions gives every browser session its own model and renderer. The model is created with the values that the controls show, both when the page opens and when you click Reset. You can also pass an existing model and renderer, for example in a notebook that only you use.

This will create an interactive visualization of your model, including:

- A grid visualization of agents
- A plot of a model metric over time
- A slider to adjust the number of agents

If your model has more than one space, give each space its own attribute name and tell `SpaceRenderer` which one to draw with the `space` argument:

```python
from mesa.visualization.solara_viz import create_space_component

# model.city is a grid and model.park is a continuous space
city_renderer = SpaceRenderer(
    model, backend="matplotlib", space="city"
).setup_agents(agent_portrayal)
park_renderer = SpaceRenderer(
    model, backend="matplotlib", space="park"
).setup_agents(agent_portrayal)

page = SolaraViz(
    model, city_renderer, components=[create_space_component(park_renderer)]
)
page
```

The first renderer is passed to `SolaraViz` as usual; each additional space goes into `components` with `create_space_component`, so both maps appear on the page.

Without `space`, the renderer draws `model.grid`, or `model.space` if the model has no grid. The name must match an attribute of the model; an unknown name raises an `AttributeError`.

```{toctree}
:hidden: true
:maxdepth: 7

Creating Your First Model <tutorials/0_first_model>
AgentSet <tutorials/1_agentset>
Agent Activation <tutorials/2_agent_activation>
Event Scheduling <tutorials/3_event_scheduling>
Time Step and Update Order <time_and_order>
Copying a Running Model <copying_models>
Adding Space <tutorials/4_adding_space>
Collecting Data <tutorials/5_collecting_data>
Basic Visualization <tutorials/6_visualization_basic>
Dynamic Agent Visualization <tutorials/7_visualization_dynamic_agents>
Visualisation using SpaceRenderer <tutorials/8_visualization_rendering_with_space_renderer>
Property Layer Visualization <tutorials/9_visualization_property_layer_visualization>
Custom Visualization Components <tutorials/10_visualization_custom>
Discrete Event Simulation <tutorials/11_discrete_event_simulation>
Hybrid ABM-DEVS Models <tutorials/12_hybrid_abm_devs>
Agent Actions <tutorials/13_agent_actions>
Best Practices <best-practices>


```
