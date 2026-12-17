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

A method decorated with `emit` sends a signal each time it is called. A signal that is sent directly with `notify` must be declared in the class attribute `emitted_signals`, which maps an emitter name to the signal types it sends.

Removing an agent does not unsubscribe its handlers. A handler is held by weak reference, so it keeps running for as long as anything still holds the agent: a partner, a list, or a reference cycle that garbage collection hasn't cleared yet. A handler that draws from `model.rng` then makes the results depend on when garbage collection runs. An agent that observes something should stop observing it in `remove()`:

```python
from mesa import Agent
from mesa.experimental.mesa_signals import ObservableSignals


class Sheep(Agent):
    def __init__(self, model):
        super().__init__(model)
        self.partner = None
        model.observe("time", ObservableSignals.CHANGED, self.on_time)

    def on_time(self, message):
        self.energy = self.model.rng.random()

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
