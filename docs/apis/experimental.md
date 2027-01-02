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
wealth_state = model.states.track_agents(model.agents, "wealth", fields="wealth")

recorder = Recorder(model)
wealth = recorder.record(wealth_state, schedule=5)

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
monthly = recorder.record(wealth_state, name="monthly_wealth", schedule=30)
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

If you run many scenarios with `run_scenarios`, you don't need a recorder. The `RunConfiguration` says which states to record, see [Scenarios](#scenarios).

Every column of a snapshot has one type, given by the schema of its state. A field that the schema leaves out gets its type from the first snapshot in which it has a value, and from then on a value that doesn't fit that type raises a `TypeError`. This also holds for a snapshot taken only to look at the data, for example by the user interface, before any recorder has started. An int fits a float column but not the other way around, so a field that starts at `0` and later holds `0.5` fails:

```python
model.states.track_model("economy", fields="mean_wealth")
# mean_wealth starts at 0, so its column becomes an int column,
# and recording 0.5 later raises a TypeError
```

Give such a field a type in the schema, or start it with a value of the right type:

```python
model.states.track_model(
    "economy", fields="mean_wealth", schema={"mean_wealth": float}
)
```

The error message says which column failed, where its type came from, and how to allow the values.

A schedule decides when a recorder records a state. Without one, the state is recorded every time unit. If you only need another interval, give the number, such as `schedule=5`. For anything else, use a `Schedule`. This records a state every 5 time units, from time 100 up to and including 500:

```python
from mesa.time import Schedule

recorder.record(wealth_state, schedule=Schedule(interval=5, start=100, end=500))
```

The recording times are `start + k * interval`. Recording goes on until the run ends, unless you give the schedule an `end` or a `count`. The `count` is the number of recording times and not of rows.

**Without a `start`, recording begins at the current time, so that you also have the state at that moment.** If you record every 5 time units from the beginning of the run, the times are 0, 5, 10, and so on. If you start at time 7, they are 7, 12, 17, and so on. A recurring event begins one interval later, so in that case it runs at 12, 17, 22, and so on. A `start` that you give can't be in the past.

Nothing happens between events, so the state of the model at a recording time is the state after the last event at or before it. Where a run pauses, for example between two `run_until` calls, therefore doesn't change what is recorded. When several recording times fall between two events, each of them gets a row by default, which gives evenly spaced data. With `repeat_unchanged=False` only the first of them is recorded, and only if an event has run since the previous recording. A pause between two runs then adds no row, and a change made by hand during a pause is only recorded once an event has run. A field that holds a `ContinuousValue` does change between events, so while its rate isn't 0, every recording time gets a row.

A schedule can't be changed once created, so several states can use the same one:

```python
weekly = Schedule(interval=7)
recorder.record(economy_state, schedule=weekly)
recorder.record(wealth_state, schedule=weekly, repeat_unchanged=False)
```

The interval can also be a function. It is called with the model and the time of a recording, and returns the time until the next one:

```python
def find_interval(model, time):
    return 1 if time < 10 else 10


recorder.record(wealth_state, schedule=Schedule(interval=find_interval))
```

**Use the time that the function is given, and not `model.time`.** A recording time often lies between two events, and `model.time` is then still the time of the last event. For a continuous value, use `value_at(time)`.

**Don't draw from `model.random` in such a function.** Recording would then change the random numbers of the model, and with them its results. If you need random intervals, use a generator of your own, such as `random.Random(1)`.

A `TableState` is for data that the model collects itself, such as trades or deaths. The model can add and remove rows, and a snapshot copies the rows that are in the table at that moment. You always have to say when a table is cleared:

```python
# Every death is recorded once, because the table is cleared after each recording
deaths = model.states.track_table(
    "deaths", fields=["agent_id", "cause"], clear_schedule=1
)
deaths.add_row({"agent_id": agent.unique_id, "cause": "hunger"})
recorder.record(deaths)

# The model decides which rows are in the table, and every recording holds all of them
regions = model.states.track_table("regions", fields=["region", "sales"], clear_schedule=None)
regions.remove_rows(lambda row: row["sales"] == 0)
regions.clear()
```

A table with a schedule is cleared just before time moves past a time of the schedule. Recorders have copied the table by then, and nothing has happened yet at the new time.

**To record every row once, the simplest way is to never clear the table, and record it at the end.** Give the table a field for the time of each event, because the `time` column is then the end of the run:

```python
trades = model.states.track_table("trades", fields=["event_time", "price"], clear_schedule=None)
recorder.record(trades, schedule="end")
```

**If the table gets too large for that, use the same schedule for clearing and recording it.** If the run stops between two times of the schedule, the rows since the last one aren't recorded. Without a `start`, both begin at the moment that you use the schedule. That is fine if you make the table and start recording it at the same time, for example in `__init__`. If you only start recording later, for example after a warm-up, give the schedule a `start`:

```python
weekly = Schedule(interval=7, start=30)
arrivals = model.states.track_table("arrivals", fields="nr", clear_schedule=weekly)
recorder.record(arrivals, schedule=weekly)
```

This table is recorded and cleared at 30, 37, 44, and so on. The first recording, at 30, has all rows since the beginning of the run. If you don't want the rows of the warm-up, remove them by hand before you continue:

```python
model.run_until(30)
arrivals.clear()
model.run_until(365)
```

Mesa can't check that the schedules are the same, because other combinations can be intended:

- If a table is recorded more often than it is cleared, the same rows are recorded again.
- If it is recorded less often, rows are cleared before they are recorded, so they are lost.
- If the interval is the same but the start is different, rows are lost as well. If the table above is made at time 0 with `clear_schedule=7`, it is cleared at 28, 35, and 42. The rows from 31 to 35 are then gone before the recording at 37.
- If the interval is a function, it has to give the same answer for the same time. The table and the recorder each call it, so with random intervals they get different times.

You can also clear a table by hand each time you have recorded it, for example in `step`. Then record it by hand as well, with `schedule=None`. With a schedule, the recorder would record the same time again once time moves on, and replace the rows by an empty table:

```python
trades = model.states.track_table("trades", fields=["buyer", "price"], clear_schedule=None)
recorder.record(trades, schedule=None)

# in the step method of the model
recorder.record_now("trades")
trades.clear()
```

The `time` column holds the time of the recording. If you need the time at which a row was added, give the table a field for it, such as `event_time`.

A `Recorder` can keep only the last snapshots of each dataset with `window_size`, to save memory. The other recorders always store the whole run, so they don't have this argument. The number applies to every dataset of the recorder, so datasets that should keep different numbers of snapshots need a recorder each.

The final state is recorded when the run is stopped with `model.stop()`, if that time is a recording time. This is the same for every kind of state. To always get the final state, use `"end"`. This needs its own name if you also record the state at other times:

```python
recorder.record(wealth_state, schedule=7)
recorder.record(wealth_state, name="final", schedule="end")
```

With `"end"`, the state is only recorded after `model.stop()`, and not when `run_until` or `run_for` returns, because the run can then still continue.

The first row, at time 0, is written when time first advances, not when the recorder is created.

To record at another moment, call `record_now` with the name of a dataset, a list of names, or nothing to record all of them. Use `schedule=None` for a dataset that should only be recorded in this way:

```python
recorder.record(wealth_state, schedule=7)
recorder.record(wealth_state, name="peaks", schedule=None)

model.run_until(31)
recorder.record_now("peaks")
```

## Locations

```{eval-rst}
.. automodule:: experimental.locations
   :members:
```

## Scenarios

`Scenario` itself is [stable](scenarios.md). The tools to run many scenarios can still change.

To run an experiment, you need three things: a model that defines what can be recorded, the scenarios to run, and a `RunConfiguration` that says how long each run takes and what to record.

```python
import pandas as pd

from mesa import Agent, Model
from mesa.experimental.scenarios import RunConfiguration, run_scenarios
from mesa.scenarios import Scenario


class Person(Agent):
    def __init__(self, model):
        super().__init__(model)
        self.wealth = 1

    def give(self):
        if self.wealth > 0:
            other = self.random.choice(self.model.agents)
            other.wealth += 1
            self.wealth -= 1
            self.model.gifts.add_row({"giver": self.unique_id})


class WealthScenario(Scenario):
    n: int = 100


class WealthModel(Model):
    def __init__(self, scenario=WealthScenario):
        super().__init__(scenario=scenario)
        Person.create_agents(self, self.scenario.n)

        # What can be recorded
        self.states.track_model("economy", fields="richest")
        self.states.track_agents(self.agents, "people", fields="wealth")
        self.gifts = self.states.track_table("gifts", fields="giver", clear_schedule=None)

    @property
    def richest(self):
        return max(person.wealth for person in self.agents)

    def step(self):
        self.agents.shuffle_do("give")


parameters = pd.DataFrame({"n": [50, 100]})
scenarios = WealthScenario.from_dataframe(parameters, replications=5, rng=42)

# What to record, and when
config = RunConfiguration(WealthModel, until=100)
config.record("economy", schedule=10)
config.record("people", schedule="end")
store = run_scenarios(scenarios, config)

# All runs in one DataFrame, with the parameters of each run
store.to_pandas("economy").groupby(["n", "time"])["richest"].mean()
```

The model doesn't need a recorder. You can record something else, or less often, without changing the model. `config.record` works like `record` of a recorder, but takes the name of the state:

| `schedule` | What you get |
|---|---|
| `10` | The state every 10 time units, from the start of the run |
| `Schedule(interval=10, start=50)` | The state at the times of a `Schedule`, here from time 50 on |
| `"end"` | The final state, also if the model stops itself |
| No `schedule` | The state every time unit |

To record a state in more than one way, give each its own name:

```python
config.record("economy", name="final", schedule="end")
```

States that you don't record aren't in the output. If you record nothing, `run_scenarios` raises an error before the first run. With an interval, the end of the run is only recorded if it is one of the recording times. Recording starts when the model has been created, so after a warm-up in `__init__`. For tables, see [Data collection](#data-collection).

**Calculated output.** Use `record` for everything that is in a state, including its final value. To calculate something from a run, such as a peak, override `extract_output`. It returns a dict of Arrow tables, and `super().extract_output(model)` gives the recorded ones:

```python
import pyarrow as pa
import pyarrow.compute as pc


class PeakConfiguration(RunConfiguration):
    def extract_output(self, model):
        economy = super().extract_output(model)["economy"]
        return {"peak": pa.table({"richest": [pc.max(economy["richest"])]})}


config = PeakConfiguration(WealthModel, until=100)
config.record("economy")
```

A model can still have a recorder of its own, for example to write files during the run. Its data is not in the output, unless you add it in `extract_output`. Give every run its own files:

```python
class MyModel(Model):
    def __init__(self, scenario):
        super().__init__(scenario=scenario)
        folder = f"results/{scenario.scenario_id}_{scenario.replication_id}"
        self.recorder = ParquetRecorder(self, output_dir=folder)
        ...  # make the states and record them
```

```{eval-rst}
.. autofunction:: mesa.experimental.scenarios.rescale_samples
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

A callback runs as an event at the current time. If the value changes inside `Model.step`, that is after the whole step. The event has the default priority, and events with the same time and priority run in the order in which they were scheduled. Changing the value or its rate can schedule the callback again, which moves it behind the others, so don't rely on its place among them.

Change a limit with `sheep.hungry.limit = 30` and stop watching with `sheep.hungry.cancel()`. `sheep.energy.value_at(time)` gives the value at another time, if nothing changes until then.

Read and assign `energy.value`, not `energy`: `sheep.energy = 50` replaces the whole object, while the old one and its thresholds keep running.

To record a value, use the attribute that holds the `ContinuousValue` as the field. The recorder then stores the value at each recording time, also if no event happens at that time:

```python
energy = model.states.track_agents(model.agents, "energy", fields="energy")
recorder.record(energy, schedule=0.5)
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

## Signals

The main part of the signals is [stable](signals.md). These parts can still change. `ObservableList` does the same as an `Observable` for a list and also signals changes made in place, and `computed_property` derives a cached value from observables. A method decorated with `emit` sends a signal each time it is called, and declares that signal itself.

Signals are not thread-safe. Computed properties must not be evaluated in several threads of one process at the same time, for example by stepping two models in parallel threads. Models in separate processes, or several models used in turn in one thread, are fine.

```{eval-rst}
.. autofunction:: mesa.experimental.signals.computed_property

.. autoclass:: mesa.experimental.signals.ObservableList

.. autoclass:: mesa.experimental.signals.ListSignals

.. autofunction:: mesa.experimental.signals.aggregate

.. autofunction:: mesa.experimental.signals.emit

.. automethod:: mesa.signals.HasEmitters.batch

.. automethod:: mesa.signals.HasEmitters.suppress

.. automethod:: mesa.signals.HasEmitters.peek

.. automethod:: mesa.signals.HasEmitters.observe_class

.. automethod:: mesa.signals.HasEmitters.unobserve_class

.. automethod:: mesa.signals.HasEmitters.clear_all_subscriptions

.. automethod:: mesa.signals.HasEmitters.clear_all_class_subscriptions
```
