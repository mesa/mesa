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
A method decorated with `emit` sends a signal each time it is called. A signal that is sent directly with `notify` must be declared in the class attribute `emitted_signals`, which maps an emitter name to the signal types it sends.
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
