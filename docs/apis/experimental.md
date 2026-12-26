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

A dataset, such as a `ModelDataSet` or `AgentDataSet`, describes what can be observed, and `take_snapshot` captures it at one moment as an Arrow record batch. Recorders store these snapshots over time.

Every column of a snapshot has one type, given by the schema of its dataset. A field that the schema leaves out gets its type from the first snapshot in which it has a value, and from then on a value that doesn't fit that type raises a `TypeError`. This also holds for a snapshot taken only to look at the data, for example by the user interface, before any recorder has started. An int fits a float column but not the other way around, so a field that starts at `0` and later holds `0.5` fails:

```python
model.data_registry.track_model(model, "economy", "mean_wealth")
# mean_wealth starts at 0, so its column becomes an int column,
# and recording 0.5 later raises a TypeError
```

Give such a field a type in the schema, or start it with a value of the right type:

```python
model.data_registry.track_model(
    model, "economy", "mean_wealth", schema={"mean_wealth": float}
)
```

The error message says which column failed, where its type came from, and how to allow the values.

A `RecordingPolicy` decides when a recorder records a dataset. It defines fixed recording times, `start_time + k * interval`, up to `end_time`. Nothing happens between events, so the state of the model at a recording time is the state after the last event before it. Where a run pauses, for example between two `run_until` calls, therefore doesn't change what is recorded. When several recording times fall between two events, each of them gets a row by default, which gives evenly spaced data. With `repeat_unchanged=False` only the first of them is recorded, and only if an event has run since the previous recording. A pause between two runs then adds no row, and a change made by hand during a pause is only recorded once an event has run. A policy can't be changed once created, so one policy can be shared by several datasets:

```python
weekly = RecordingPolicy(interval=7)
recorder = DataRecorder(model, {"economy": weekly, "wealth": weekly})
```

A `DataRecorder` or `JSONDataRecorder` can keep only the last snapshots of each dataset with `window_size`. That number applies to every dataset of the recorder, so datasets that should keep different numbers of snapshots need a recorder each.

The final state is recorded when the run is stopped with `model.stop()`, if that time is a recording time. The first row, at time 0, is written when time first advances, not when the recorder is created.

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

A `ContinuousState` holds a value that changes at a constant rate, such as the energy of a sheep. Set `rate` whenever the behaviour of the agent changes. `when_below` and `when_above` call a method when the value reaches a limit, without checking it every step.

```python
from mesa import Agent
from mesa.experimental.states import ContinuousState


class Sheep(Agent):
    def __init__(self, model):
        super().__init__(model)
        self.energy = ContinuousState(self, 100, rate=-1)
        self.hungry = self.energy.when_below(20, self.rest)
        self.energy.when_below(0, self.remove)

    def run(self):
        self.energy.rate = -5

    def rest(self):
        self.energy.rate = -0.5

    def eat(self, amount):
        self.energy.value += amount
```

The first argument is the agent or model that the state belongs to. When an agent is removed, the thresholds on its states stop firing.

A threshold also fires when the value is already at or past the limit at creation. With `when_below(20, self.rest)` and `when_above(80, self.recover)`, a sheep that starts at 100 calls `recover` right away. If that isn't what you want, check for it in the callback.

Thresholds that are reached together all fire, even if the first callback moves the value back. Put a choice, such as eating a reserve or dying, in one callback.

A callback runs as an event at the current time. If the value changes inside `Model.step`, that is after the whole step. The order of events at the same time isn't fixed.

Change a limit with `sheep.hungry.limit = 30` and stop watching with `sheep.hungry.cancel()`. `sheep.energy.value_at(time)` gives the value at another time, if nothing changes until then.

Read and assign `energy.value`, not `energy`: `sheep.energy = 50` replaces the state object, while the old one and its thresholds keep running. Data collection accepts `"energy.value"` as a field. `AgentSet` methods such as `agg` don't accept dotted names, so give them a property that returns `self.energy.value`.

A rate is a number, so it doesn't follow the attributes it was calculated from. Assign it again when they change. For motion under acceleration, see the [tram example](https://mesa.readthedocs.io/latest/examples/experimental/tram_model.html).

```{eval-rst}
.. automodule:: experimental.states.state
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
