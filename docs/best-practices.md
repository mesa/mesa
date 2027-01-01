# Best Practices

Here are some general principles that have proven helpful for developing models.

## Model Layout

A model should be contained in a folder named with lower-case letters and
underscores, such as `wolf_sheep`. Within that directory:

- `Readme.md` describes the model, how to use it, and any other details.
- `model.py` should contain the model class.
- `agents.py` should contain the agent class(es).
- `app.py` should contain the Solara-based visualization code (optional).

You can add more files as needed, for example:
- `run.py` could contain the code to run the model.
- `analysis.py` could contain any analysis code.

Input data can be stored in a `data` directory, output data in an `output`, processed results in a `results` directory, images in an `images` directory, etc.

All our [examples](examples) follow this layout.

## Randomization

If your model involves some random choice, you can use the built-in `random`
property that many Mesa objects have, including `Model`, `Agent`, and `AgentSet`. This works exactly
like the built-in `random` library.

```python
class AwesomeModel(Model):
  # ...

  def cool_method(self):
    interesting_number = self.random.random()
    print(interesting_number)

class AwesomeAgent(Agent):
  # ...
  def __init__(self, model):
    super().__init__(model)
    # ...

  def my_method(self):
    random_number = self.random.randint(0, 100)
```

`Agent.random` is just a convenient shorthand in the Agent class to `self.model.random`. If you create your own `AgentSet`
instances, you have to pass `random` explicitly. Typically, you can simply do, in a Model instance,
`my_agentset = AgentSet([], random=self.random)`. This ensures that `my_agentset` uses the same random
number generator as the rest of the model.


Models also expose `self.rng`, a NumPy `Generator`, which is useful for vectorized random draws.

When a model object is created without a seed, its random number generators are
seeded from fresh operating system entropy, so every run differs. The seed determines
the sequence of random numbers; if you instantiate a model with the same seed, you will
get the same results. To allow you to set the seed, make sure your model has an `rng`
argument in its `__init__` and passes it on to `super().__init__()`.

```python
class AwesomeModel(Model):

  def __init__(self, rng=None):
    super().__init__(rng=rng)
    ...

  def cool_method(self):
    interesting_number = self.random.random()
    print(interesting_number)

model0 = AwesomeModel(rng=0)
model1 = AwesomeModel(rng=0)

print(model0.random.random() == model1.random.random())
# True
```

When you pass the same NumPy `Generator` to two models, each model draws from
its own copy of it through `model.rng`, so the generator you passed doesn't
advance and both models start with the same draws. Each model also has its own
`model.random`, seeded from the generator's initial seed sequence. Those two
`model.random` instances therefore start with the same draws, even if you
advance the NumPy generator between model creations.

```python
import numpy as np
from mesa import Model

generator = np.random.default_rng(42)
first = Model(rng=generator)
generator.random()
second = Model(rng=generator)

print(first.random.random() == second.random.random())
# True
```

For distinct, reproducible streams, give each model its own integer seed or
its own generator from `generator.spawn()`:

```python
import numpy as np
from mesa import Model

model0 = Model(rng=0)
model1 = Model(rng=1)

generator = np.random.default_rng(42)
first_generator, second_generator = generator.spawn(2)
model2 = Model(rng=first_generator)
model3 = Model(rng=second_generator)
```

`scenario.spawn_replications(n)` (experimental) does the same for you: create
a scenario with an integer seed and pass each child from
`scenario.spawn_replications(n)` to a separate model.

With the same seed, two scenarios only get the same random numbers until one of
them draws more or fewer. So don't draw conclusions from a single seed. Run both
scenarios with the same set of seeds, and look at the difference per seed.
