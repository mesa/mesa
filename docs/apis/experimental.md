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

Libraries that support Arrow can read a dataset directly, such as Polars with `pl.DataFrame(wealth)`.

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

If you run many scenarios with `run_scenarios`, use a `Recorder`. The data of every scenario is then collected for you, and is written to disk if you pass a `DiskStore` as `store`. The store keeps the types of the recorder, and its `to_pandas` gives the data of all runs in one table. If you want separate files instead, use the ids of the scenario in the path:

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

A `RecordingPolicy` decides when a recorder records a state. It takes the `interval`, `start`, `end` and `count` of a `Schedule`. The recording times are `start + k * interval`. The first is at time 0, unless you give it a `start`. Recording goes on until the run ends, unless you give it an `end` or a `count`. The `count` is the number of recording times and not of rows. Nothing happens between events, so the state of the model at a recording time is the state after the last event at or before it. Where a run pauses, for example between two `run_until` calls, therefore doesn't change what is recorded. When several recording times fall between two events, each of them gets a row by default, which gives evenly spaced data. With `repeat_unchanged=False` only the first of them is recorded, and only if an event has run since the previous recording. A pause between two runs then adds no row, and a change made by hand during a pause is only recorded once an event has run. A field that holds a `ContinuousValue` does change between events, so while its rate isn't 0, every recording time gets a row. A policy can't be changed once created, so one policy can be shared by several states:

```python
weekly = RecordingPolicy(interval=7)
recorder.record(economy_state, policy=weekly)
recorder.record(wealth_state, policy=weekly)
```

The interval can also be a function. It is called with the model and the time of a recording, and returns the time until the next one:

```python
def find_interval(model, time):
    return 1 if time < 10 else 10


recorder.record(wealth_state, interval=find_interval)
```

**Use the time that the function is given, and not `model.time`.** A recording time often lies between two events, and `model.time` is then still the time of the last event. For a continuous value, use `value_at(time)`. With a function, a recording that is made after the start begins at the time at which it is made, because Mesa doesn't know the earlier times.

**Don't draw from `model.random` in such a function.** Recording would then change the random numbers of the model, and with them its results. If you need random intervals, use a generator of your own, such as `random.Random(1)`.

A `TableState` is for data that the model collects itself, such as trades or deaths. The model can add and remove rows, and a snapshot copies the rows that are in the table at that moment. You always have to say when a table is cleared:

```python
from mesa.time import Schedule

# Every death is recorded once, because the table is cleared after each recording
deaths = model.states.track_table(
    "deaths", ["agent_id", "cause"], clear_schedule=Schedule(interval=1)
)
deaths.add_row({"agent_id": agent.unique_id, "cause": "hunger"})
recorder.record(deaths)

# The model decides which rows are in the table, and every recording holds all of them
regions = model.states.track_table("regions", ["region", "sales"], clear_schedule=None)
regions.remove_rows(lambda row: row["sales"] == 0)
regions.clear()
```

A table with a schedule is cleared just before time moves past a time of the schedule. Recorders have copied the table by then, and nothing has happened yet at the new time.

**To record every row once, clear a table at the same times as it is recorded.** Mesa can't check this for you, because other combinations can be intended:

- If a table is recorded more often than it is cleared, the same rows are recorded again.
- If it is recorded less often, rows are cleared before they are recorded, so they are lost.
- If the interval is the same but the start is different, rows are lost as well.
- If the interval is a function, it has to give the same answer for the same time. The table and the recorder each call it, so with random intervals they get different times.

A schedule starts at time 0, unless you give it a `start`. A `RecordingPolicy` does the same. If you record from a later time, for example because the model has a warm-up, use the same `start` for both:

```python
arrivals = model.states.track_table(
    "arrivals", "nr", clear_schedule=Schedule(interval=7, start=30)
)
recorder.record(arrivals, interval=7, start=30)
```

This table is recorded and cleared at 30, 37, 44 and so on. Without `start=30` it is cleared at 28, 35 and 42, so the rows from 31 to 35 are gone before the recording at 37. The first recording, at 30, has all rows since the beginning of the run. If you don't want the rows of the warm-up, remove them by hand before you continue:

```python
model.run_until(30)
arrivals.clear()
model.run_until(365)
```

You can also clear a table by hand each time you have recorded it, for example in `step`. Then record it by hand as well, with `interval=None`. A policy with an interval would record the same time again once time moves on, and replace the rows by an empty table:

```python
trades = model.states.track_table("trades", ["buyer", "price"], clear_schedule=None)
recorder.record(trades, interval=None)

# in the step method of the model
recorder.record_now("trades")
trades.clear()
```

The `time` column holds the time of the recording. If you need the time at which a row was added, give the table a field for it, such as `event_time`.

A `Recorder` can keep only the last snapshots of each dataset with `window_size`, to save memory. The other recorders always store the whole run, so they don't have this argument. The number applies to every dataset of the recorder, so datasets that should keep different numbers of snapshots need a recorder each.

The final state is recorded when the run is stopped with `model.stop()`, if that time is a recording time. This is the same for every kind of state. To also keep the state of a run that stops between two recording times, let the model record when it sends the `RUN_ENDED` signal. This also works with `run_scenarios`:

```python
from mesa.experimental.mesa_signals import ModelSignals


class MyModel(Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.data_recorder = Recorder(self)
        ...  # make the states and record them
        self.observe("model", ModelSignals.RUN_ENDED, self.record_end)

    def record_end(self, signal):
        self.data_recorder.record_now()
```

Don't call `record_now()` just before `stop()` instead. If an agent stops the model during a step, the rest of that step still runs, and what the other agents do is then not in the recording. `RUN_ENDED` is sent after that step.

The first row, at time 0, is written when time first advances, not when the recorder is created.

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
.. automodule:: experimental.scenarios.store
   :members: Store, InMemoryStore
```

```{eval-rst}
.. automodule:: experimental.scenarios.disk_store
   :members:
```

## Continuous values

A `ContinuousValue` holds a value that changes at a constant rate, such as the energy of a sheep. Set `rate` whenever the behaviour of the agent changes. `when_below` and `when_above` call a method when the value reaches a limit, without checking it every step.

```python
from mesa import Agent
from mesa.experimental.continuous_values import ContinuousValue


class Sheep(Agent):
    def __init__(self, model):
        super().__init__(model)
        self.energy = ContinuousValue(self, 100, rate=-1)
        self.hungry = self.energy.when_below(20, self.rest)
        self.energy.when_below(0, self.remove)

    def run(self):
        self.energy.rate = -5

    def rest(self):
        self.energy.rate = -0.5

    def eat(self, amount):
        self.energy.value += amount
```

The first argument is the agent or model that the value belongs to. When an agent is removed, the thresholds on its values stop firing.

A threshold also fires when the value is already at or past the limit at creation. With `when_below(20, self.rest)` and `when_above(80, self.recover)`, a sheep that starts at 100 calls `recover` at the start of the run, or after the current event if it's created during the run. If that isn't what you want, check for it in the callback.

Thresholds that are reached together all fire, even if the first callback moves the value back. Put a choice, such as eating a reserve or dying, in one callback.

A callback runs as an event at the current time. If the value changes inside `Model.step`, that is after the whole step. The order of events at the same time isn't fixed.

Change a limit with `sheep.hungry.limit = 30` and stop watching with `sheep.hungry.cancel()`. `sheep.energy.value_at(time)` gives the value at another time, if nothing changes until then.

Read and assign `energy.value`, not `energy`: `sheep.energy = 50` replaces the whole object, while the old one and its thresholds keep running.

To record a value, use the attribute that holds the `ContinuousValue` as the field. The recorder then stores the value at each recording time, also if no event happens at that time:

```python
energy = model.states.track_agents(model.agents, "energy", "energy")
recorder.record(energy, interval=0.5)
```

Don't record `"energy.value"`, or a property that uses it. That is read at the current model time, which is the time of the last event, so it gives an old value for the recording times after that. The same holds for a property that uses `model.time`. If something changes between events, use a `ContinuousValue` for it. Calculate what follows from it afterwards.

For a total, you don't need to do that. A property of the model can return it as a new `ContinuousValue`, so you can use `"total_energy"` as the field:

```python
@property
def total_energy(self):
    energy = [sheep.energy for sheep in self.agents]
    return ContinuousValue(
        self, sum(e.value for e in energy), rate=sum(e.rate for e in energy)
    )
```

You can only read such a total. Setting its `value` changes nothing, and a threshold on it doesn't follow later changes.

To use the value in `AgentSet` methods such as `agg`, add a property to the agent:

```python
@property
def energy_level(self):
    return self.energy.value
```

Use a normal `@property` for anything that is calculated from a value. A `computed_property` keeps its old result when the value or rate changes, until time moves on.

A rate is a number, so it doesn't follow the attributes it was calculated from. Assign it again when they change. For motion under acceleration, see the [tram example](https://github.com/mesa/mesa-examples/tree/main/examples/tram_model).

```{eval-rst}
.. automodule:: experimental.continuous_values.continuous_value
   :members:
```

## Resources

A `Resource` is something with a limited number of places, such as a room with beds or a charging station. Agents request a place, and wait in its queue when it's full.

```python
from mesa import Agent, Model
from mesa.experimental.resources import Resource


class Car(Agent):
    def __init__(self, model):
        super().__init__(model)
        self.claim = model.chargers.request(self, self.charge)
        self.giving_up = model.schedule_event(self.remove, after=20)

    def charge(self):
        self.giving_up.cancel()
        self.model.schedule_event(self.remove, after=30)


model = Model()
model.chargers = Resource(model, capacity=2)
Car.create_agents(model, 5)
model.run_for(100)
model.chargers.waits  # [(0.0, True), (0.0, True), (20.0, False), ...]
```

`request` returns a claim. `claim.release()` gives up the place, or leaves the queue if the agent is still waiting. Removing an agent releases its claims, so here a car that leaves makes room for the next one.

The callback runs as an event at the time the agent gets its place, so it can use `self.claim`. Claims with a higher `priority` go first, but don't take a place that's already in use.

An agent that needs places in several resources can request the next one in the callback of the first. Let all agents request them in the same order, or they can end up waiting for each other forever.

If the places are people who make their own choices, such as doctors who take breaks, make them agents instead.

```{eval-rst}
.. automodule:: experimental.resources
   :members:
```

## Signals

Signals let objects react to changes in other objects. Declare an `Observable` as a class attribute of a `HasEmitters` subclass; assigning a new value to it emits a signal to every subscribed handler. `ObservableList` does the same for a list and also signals changes made in place, and `computed_property` derives a cached value from observables.

Signals are not thread-safe. Computed properties must not be evaluated in several threads of one process at the same time, for example by stepping two models in parallel threads. Models in separate processes, or several models used in turn in one thread, are fine.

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
