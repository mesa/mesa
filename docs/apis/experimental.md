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

## Data Collection

A state, such as a `ModelState` or `AgentState`, describes what can be observed, and `take_snapshot` captures it at one moment as an Arrow record batch. A recorder stores these snapshots over time. Its `record` method returns a `Dataset`, which holds the recorded history of one state:

```python
wealth_state = model.states.track_agents(model.agents, "wealth", "wealth")

recorder = Recorder(model)
wealth = recorder.record(wealth_state, interval=5)

model.run_for(100)
model.stop()
wealth.to_pandas()  # or wealth.to_arrow()
```

A dataset can be read at any time, also during a run. `recorder.datasets` gives all datasets of a recorder by name.

A dataset keeps its recorder in memory, and with it the model and all its agents. If you do many runs and only need the data, keep the result of `to_pandas()` or `to_arrow()` instead of the dataset.

A state can be recorded more than once. Each recording gives its own dataset. A dataset gets the name of its state, so the second one needs a name of its own:

```python
daily = recorder.record(wealth_state)
monthly = recorder.record(wealth_state, name="monthly_wealth", interval=30)
```

The name of a dataset is also the name of its file or table, in a recorder that writes to files or a database. So `record` raises an error for a name that doesn't follow these rules:

- It consists of letters, digits, spaces, `_` and `-`, and starts and ends with a letter, a digit or `_`.
- It doesn't start with `sqlite_`.
- It differs from the other names in the recorder in more than upper and lower case.

These rules are the same for every recorder, also if it only keeps data in memory. You can therefore switch to another recorder without changing any names. If a state has a name that doesn't fit, give the dataset another one with `name`.

A `Recorder` keeps its data in memory. A `JSONRecorder`, `ParquetRecorder` or `SQLRecorder` writes it to disk, in a JSON or Parquet file for every dataset, or in a table of a SQLite database. All of them have the same columns. Give every run its own output:

```python
for seed in range(10):
    model = MoneyModel(rng=seed)
    with ParquetRecorder(model, output_dir=f"results/{seed}") as recorder:
        recorder.record(model.states["wealth"])
        model.run_for(100)
        model.stop()

pd.read_parquet("results/0/wealth.parquet")
```

- **`record` creates the file or table right away, and raises if there is already one.** You can't lose the data of an earlier run by accident. To run the same model again and replace its data, use `if_exists="replace"`. If you still have the dataset of the earlier run, using it then raises a `RuntimeError`. Don't use `"replace"` for runs that take place at the same time. They would replace each other's data, and most of them then fail.
- **Files are written in batches.** The last rows are in the file once the recorder is closed, at the end of a `with` block or with `recorder.close()`. They are also written when you read a dataset and when Python exits.
- **A closed recorder can't be used anymore.** Read the data before you close it, or read the file or database.

If you run many scenarios with `run_scenarios`, use a `Recorder`. The data of every scenario is then collected for you, and is written to disk if you pass a `DiskStore` as `store`. If you want separate files instead, use the ids of the scenario in the path:

```python
class MyModel(Model):
    def __init__(self, scenario):
        super().__init__(scenario=scenario)
        folder = f"results/{scenario.scenario_id}_{scenario.replication_id}"
        self.data_recorder = ParquetRecorder(self, output_dir=folder)
        ...  # make the states and record them
```

Every column of a snapshot has one type, given by the schema of its state. A field that the schema leaves out gets its type from the first snapshot in which it has a value, and from then on a value that doesn't fit that type raises a `TypeError`. This also holds for a snapshot taken only to look at the data, for example by the user interface, before any recorder has started. An int fits a float column but not the other way around, so a field that starts at `0` and later holds `0.5` fails:

```python
model.states.track_model("economy", "mean_wealth")
# mean_wealth starts at 0, so its column becomes an int column,
# and recording 0.5 later raises a TypeError
```

Give such a field a type in the schema, or start it with a value of the right type:

```python
model.states.track_model(
    "economy", "mean_wealth", schema={"mean_wealth": float}
)
```

The error message says which column failed, where its type came from, and how to allow the values.

A `RecordingPolicy` decides when a recorder records a state. It defines fixed recording times, `start_time + k * interval`, up to `end_time`. Nothing happens between events, so the state of the model at a recording time is the state after the last event at or before it. Where a run pauses, for example between two `run_until` calls, therefore doesn't change what is recorded. When several recording times fall between two events, each of them gets a row by default, which gives evenly spaced data. With `repeat_unchanged=False` only the first of them is recorded, and only if an event has run since the previous recording. A pause between two runs then adds no row, and a change made by hand during a pause is only recorded once an event has run. A policy can't be changed once created, so one policy can be shared by several states:

```python
weekly = RecordingPolicy(interval=7)
recorder.record(economy_state, policy=weekly)
recorder.record(wealth_state, policy=weekly)
```

A `Recorder` can keep only the last snapshots of each dataset with `window_size`, to save memory. The other recorders always store the whole run, so they don't have this argument. The number applies to every dataset of the recorder, so datasets that should keep different numbers of snapshots need a recorder each.

The final state is recorded when the run is stopped with `model.stop()`, if that time is a recording time. Rows added to a `TableState` since its last recording are stored as well, with the time of the stop, unless the run stops before `start_time` or after `end_time`. The first row, at time 0, is written when time first advances, not when the recorder is created.

To record at another moment, call `record_now` with the name of a dataset, a list of names, or nothing to record all of them. Use `interval=None` for a dataset that should only be recorded in this way:

```python
recorder.record(wealth_state, interval=7)
recorder.record(wealth_state, name="peaks", interval=None)

model.run_until(31)
recorder.record_now("peaks")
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

Signals are not thread-safe. Computed properties and the rates of a `ContinuousState` must not be evaluated in several threads of one process at the same time, for example by stepping two models in parallel threads. Models in separate processes, or several models used in turn in one thread, are fine.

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
