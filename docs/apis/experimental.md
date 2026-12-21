# Experimental
This namespace contains experimental features. These are under development, and their API is not necessarily stable.

## Actions

```{eval-rst}
.. automodule:: experimental.actions.actions
   :members:
```

## Continuous Space

```{eval-rst}
.. automodule:: experimental.continuous_space.continuous_space
   :members:
```

```{eval-rst}
.. automodule:: experimental.continuous_space.continuous_space_agents
   :members:
```

## Data collection

`mesa.experimental.data_collection` is the new-style data collection API. It separates what to observe, when to record it and where it is stored.

- `model.data_registry` is a `DataRegistry` that tracks what to observe. `track_model(model, name, fields)` and `track_agents(agents, name, fields)` register a dataset under a name and return it. `track_agents_numpy(agent_type, name, fields)` does the same for a whole agent class with NumPy storage.
- A recorder takes a configuration for the datasets it records and stores snapshots of them as the model runs. `DataRecorder` keeps them in memory, and `JSONDataRecorder`, `ParquetDataRecorder` and `SQLDataRecorder` write them out.
- `DatasetConfig` sets when a dataset is recorded: `interval`, `start_time`, `end_time` and `window_size`.

A recorder only records the datasets named in its configuration, and it collects on the model's `TIME_ADVANCING` signal and once more when the run ends.

The example tracks one model-level field and one agent-level field, records the model field every step and agent wealth every five steps, then reads both back as DataFrames.

```python
import mesa
from mesa.experimental.data_collection import DataRecorder, DatasetConfig


class Trader(mesa.Agent):
    def __init__(self, model, wealth):
        super().__init__(model)
        self.wealth = wealth

    def step(self):
        self.wealth += self.random.randint(-1, 1)


class Economy(mesa.Model):
    def __init__(self, n=10, rng=None):
        super().__init__(rng=rng)
        Trader.create_agents(self, n, self.rng.integers(1, 10, n))

    def step(self):
        self.agents.shuffle_do("step")


model = Economy(rng=42)
model.data_registry.track_model(model, "economy", ["time"])
model.data_registry.track_agents(model.agents, "wealth", "wealth")

recorder = DataRecorder(
    model,
    {"economy": {}, "wealth": DatasetConfig(interval=5)},
)
model.run_for(10)

model_data = recorder.get_table_dataframe("economy")
agent_data = recorder.get_table_dataframe("wealth")
```

`model_data` has one row per collection with a `time` column. `agent_data` has one row per agent per collection, with `unique_id`, the tracked fields and `time`.

`DataRegistry.close()` closes every dataset. Agents created after that are no longer added to any of them.

```{eval-rst}
.. automodule:: experimental.data_collection.dataset
   :members: DataRegistry, DataSet, ModelDataSet, AgentDataSet, NumpyAgentDataSet, TableDataSet
```

```{eval-rst}
.. automodule:: experimental.data_collection.basedatarecorder
   :members: BaseDataRecorder, DatasetConfig
```

```{eval-rst}
.. automodule:: experimental.data_collection.datarecorders
   :members: DataRecorder, JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder
```

## Locations

```{eval-rst}
.. automodule:: experimental.locations
   :members:
```

## Scenarios

```{eval-rst}
.. automodule:: experimental.scenarios.scenario
   :members:
```

```{eval-rst}
.. automodule:: experimental.scenarios.runner
   :members:
```

```{eval-rst}
.. automodule:: experimental.scenarios.disk_store
   :members:
```

## States

```{eval-rst}
.. automodule:: experimental.states.state
   :members:
```

## Signals

Signals let objects react to changes in other objects. Declare an `Observable` as a class attribute of a `HasEmitters` subclass; assigning a new value to it emits a signal to every subscribed handler. `ObservableList` does the same for a list and also signals changes made in place, and `computed_property` derives a cached value from observables.

A class declares the signals it sends in the class attribute `emitted_signals`, which maps an emitter name to an enum of signal types or to a set of them. A signal that is sent directly with `notify` must be declared there. A method decorated with `emit` sends a signal each time it is called and declares that signal itself. Declarations under the same name are combined, also with those of parent classes, so a subclass adds signals by declaring a new enum. Signals are compared by their value, so two enums under one name can't have members with the same value. An emitter name can't also be the name of an observable.

Removing an agent does not unsubscribe its handlers. A handler keeps running for as long as anything still holds the agent, such as a partner or a list. An agent that observes something should unsubscribe in `remove()`:

```python
from mesa import Agent
from mesa.experimental.mesa_signals import ObservableSignals


class Sheep(Agent):
    def __init__(self, model):
        super().__init__(model)
        model.observe("time", ObservableSignals.CHANGED, self.on_time)

    def on_time(self, message):
        self.age = self.model.time

    def remove(self):
        self.model.unobserve("time", ObservableSignals.CHANGED, self.on_time)
        super().remove()
```

```{eval-rst}
.. autoclass:: experimental.mesa_signals.Observable

.. autoclass:: experimental.mesa_signals.HasEmitters
   :members: observe, unobserve, observe_class, unobserve_class, clear_all_subscriptions, clear_all_class_subscriptions, notify, batch, suppress, peek

.. autofunction:: experimental.mesa_signals.computed_property

.. autoclass:: experimental.mesa_signals.ObservableList

.. autofunction:: experimental.mesa_signals.emit

.. autoclass:: experimental.mesa_signals.Message

.. autoclass:: experimental.mesa_signals.ObservableSignals

.. autoclass:: experimental.mesa_signals.ListSignals

.. autoclass:: experimental.mesa_signals.ModelSignals
   :members:
   :undoc-members:

.. autoclass:: experimental.mesa_signals.SignalType

.. autofunction:: experimental.mesa_signals.aggregate
```
