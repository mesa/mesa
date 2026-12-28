# Wolf-Sheep Predation Model

## Summary

A simple ecological model, consisting of three agent types: wolves, sheep, and grass. The wolves and the sheep wander around a continuous meadow at random, and the grass grows on a grid of patches over the same area. Wolves and sheep both expend energy moving around, and replenish it by eating. Sheep eat the grass on the patch below them, and wolves eat sheep on their patch.

If wolves and sheep have enough energy, they reproduce, creating a new wolf or sheep (in this simplified model, only one parent is needed for reproduction). The grass on each cell regrows at a constant rate. If any wolves and sheep run out of energy, they die.

The model demonstrates several Mesa concepts and features:
 - Locations (`mesa.experimental.locations`): each animal has a `position` in the continuous meadow, and a grid `cell` that follows it
 - Drawing agents at their exact position on top of a grid, with `x` and `y` in the portrayal
 - A `ContinuousValue` (`mesa.experimental.continuous_values`): the energy of an animal goes down by itself, and the animal starves at the moment it reaches 0. In NetLogo's model it still takes its next step first, and survives if it finds food there
 - Multiple agent types (wolves, sheep, grass)
 - Agents inheriting a behavior (random movement) from an abstract parent
 - Writing a model composed of multiple files.
 - Dynamically adding and removing agents from the model

## How to Run

Install Mesa with the recommended dependencies, following the [installation instructions](https://mesa.readthedocs.io/latest/#installation-options). Then run the example from this folder:

```bash
solara run app.py
```

Open the displayed local URL in your browser.

## Files

* ``agents.py``: Defines the ``Animal`` base class, which implements random movement and reproduction, and the ``Wolf``, ``Sheep`` and ``GrassPatch`` agents.
* ``model.py``: Defines the Wolf-Sheep Predation model itself.
* ``app.py``: Sets up the interactive visualization (``solara run app.py``).

## Further Reading

This model is closely based on the NetLogo Wolf-Sheep Predation Model:

Wilensky, U. (1997). NetLogo Wolf Sheep Predation model. http://ccl.northwestern.edu/netlogo/models/WolfSheepPredation. Center for Connected Learning and Computer-Based Modeling, Northwestern University, Evanston, IL.

See also the [Lotka–Volterra equations
](https://en.wikipedia.org/wiki/Lotka%E2%80%93Volterra_equations) for an example of a classic differential-equation model with similar dynamics.
