# Signals

Signals let objects react to changes in other objects. Declare an `Observable` as a class attribute of a `HasEmitters` subclass; assigning a new value to it emits a signal to every subscribed handler. `Model` already is such a subclass.

A class declares the signals it sends in the class attribute `emitted_signals`, which maps an emitter name to an enum of signal types or to a set of them. A signal that is sent directly with `notify` must be declared there. A method decorated with `emit` sends a signal each time it is called and declares that signal itself. Declarations under the same name are combined, also with those of parent classes, so a subclass adds signals by declaring a new enum. Signals are compared by their value, so two enums under one name can't have members with the same value. An emitter name can't also be the name of an observable.

Removing an agent does not unsubscribe its handlers. A handler keeps running for as long as anything still holds the agent, such as a partner or a list. An agent that observes something should unsubscribe in `remove()`:

```python
from mesa import Agent
from mesa.signals import ObservableSignals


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

Of the methods of `HasEmitters`, only `observe`, `unobserve` and `notify` are stable. The others can still change, just like the names in [`mesa.experimental.signals`](experimental.md#signals).

```{eval-rst}
.. autoclass:: mesa.signals.Observable

.. autoclass:: mesa.signals.HasEmitters
   :members: observe, unobserve, notify

.. autofunction:: mesa.signals.emit

.. autoclass:: mesa.signals.Message

.. autoclass:: mesa.signals.ObservableSignals

.. autoclass:: mesa.signals.ModelSignals
   :members:
   :undoc-members:

.. autoclass:: mesa.signals.SignalType
```
