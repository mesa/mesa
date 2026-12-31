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

## Comparing scenarios

To see what a change does, run both scenarios with the same seeds, and look at the difference per seed:

```python
def run(infect, seed):
    model = Outbreak(infect, rng=seed)
    model.run_for(60)
    return model.ill_days

seeds = range(100)
base = np.array([run(0.10, seed) for seed in seeds])
policy = np.array([run(0.09, seed) for seed in seeds])

effect = policy - base
error = 1.96 * effect.std(ddof=1) / len(effect) ** 0.5
print(f"{effect.mean():.0f} ± {error:.0f}")
```

The ± is a 95% confidence interval. If it's too wide to say anything, use more seeds. Don't draw conclusions from a single seed: as soon as one scenario draws a random number more or less, everything after that gets different numbers, and the two runs differ by luck as well.

This shows how much the shared seeds help:

```python
gain = (base.var(ddof=1) + policy.var(ddof=1)) / effect.var(ddof=1)
```

With a gain of 5, you need about 5 times fewer runs than with unrelated seeds. Around 1, sharing seeds doesn't help. The comparison is still valid, and if your runs are fast, more seeds are the simplest solution.

### Keeping the random numbers the same

If runs are slow, or you want to know which agents a change affects, you can keep the numbers the same for longer. Give every agent the same amount of numbers at the start of each step, also if it won't use them. Here, each agent has four friends:

```python
class Person(Agent):
    def step(self):
        if self.ill:
            for friend, luck in zip(self.friends, self.luck):
                # Before: self.random.random() < self.model.infect
                if not friend.ill and luck < self.model.infect:
                    friend.ill = True

class Outbreak(Model):
    def step(self):
        luck = self.rng.random((len(self.agents), 4)).tolist()
        for person, numbers in zip(self.agents, luck):
            person.luck = numbers
        self.agents.shuffle_do("step")
```

Draw these from `model.rng`, and use it for nothing else during the run. Methods such as `shuffle_do` and `select_random_cell` use `model.random`, so they don't shift these numbers.

Check the gain again afterwards. It gets smaller as the two scenarios grow apart, and it can disappear when agents are added or removed, because the numbers then go to other agents. Also check that the average of each scenario is still about the same as before. If it isn't, you changed the model, and not only its random numbers.
