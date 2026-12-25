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

Give every run its own files or database, for example with an `output_dir` or `db_path` per seed. If a later run writes to the same output, it replaces the data. The dataset of the earlier run then raises a `RuntimeError`, instead of returning the data of the later run.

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

A `RecordingPolicy` decides when a recorder records a state. It defines fixed recording times, `start_time + k * interval`, up to `end_time`. Nothing happens between events, so the state of the model at a recording time is the state after the last event before it. Where a run pauses, for example between two `run_until` calls, therefore doesn't change what is recorded. When several recording times fall between two events, each of them gets a row by default, which gives evenly spaced data. With `repeat_unchanged=False` only the first of them is recorded, and only if an event has run since the previous recording. A pause between two runs then adds no row, and a change made by hand during a pause is only recorded once an event has run. A policy can't be changed once created, so one policy can be shared by several states:

```python
weekly = RecordingPolicy(interval=7)
recorder.record(economy_state, policy=weekly)
recorder.record(wealth_state, policy=weekly)
```

A `TableState` is for data that the model collects itself, such as trades or deaths. The model can add and remove rows, and a snapshot copies the rows that are in the table at that moment. You always have to say when a table is cleared:

```python
from mesa.time import Schedule

# Every death is recorded once, because the table is cleared after each recording
deaths = model.states.track_table(
    "deaths", ["agent_id", "cause"], clear_schedule=Schedule(interval=1)
)
deaths.add_row({"agent_id": agent.unique_id, "cause": "hunger"})
recorder.record(deaths)

# The model decides which rows are in the table
regions = model.states.track_table("regions", ["region", "sales"], clear_schedule=None)
regions.remove_rows(lambda row: row["sales"] == 0)
regions.clear()
```

A table with a schedule is cleared just before time moves past a time of the schedule. Recorders have copied the table by then, and nothing has happened yet at the new time. For data in which every row should be recorded once, use the same interval for clearing and for recording. If a table is recorded more often than it is cleared, the same rows are recorded again. If it is recorded less often, rows are cleared before they are recorded. Don't clear a table in a recurring event, because recorders copy it after all events at that time have run, and then find it empty.

The `time` column holds the time of the recording. If you need the time at which a row was added, give the table a field for it, such as `event_time`.

A `Recorder` or `JSONRecorder` can keep only the last snapshots of each dataset with `window_size`. That number applies to every dataset of the recorder, so datasets that should keep different numbers of snapshots need a recorder each.

The final state is recorded when the run is stopped with `model.stop()`, if that time is a recording time. This is the same for every kind of state. To also keep the state of a run that stops between two recording times, call `recorder.record_now()` before `model.stop()`. The first row, at time 0, is written when time first advances, not when the recorder is created.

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
