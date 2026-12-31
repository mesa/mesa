---
file_format: mystnb
kernelspec:
  name: python3
---

# Copying a running model

You can copy a model halfway through a run and let both go on, for example to try a policy from the moment it becomes necessary. Mesa promises:

> A `copy.deepcopy` of a model goes on exactly like the original, if you make it between runs and the model doesn't record to a file or database.

*Between runs* means after `run_for` or `run_until` has returned. There is no such promise for `pickle`, which also needs all of your own code to be picklable.

A copy often takes as long as a few to a few dozen steps. If your model is fast, running it again from the start with the same seed gives the same result.

## What does a change do?

A copy keeps the random numbers of the original. So if you change something in the copy, both runs differ only by that change and what follows from it:

```{code-cell} ipython3
import copy

from mesa.examples.advanced.wolf_sheep.agents import Sheep
from mesa.examples.advanced.wolf_sheep.model import WolfSheep, WolfSheepScenario

model = WolfSheep(WolfSheepScenario(rng=1))
model.run_for(100)

policy = copy.deepcopy(model)
for sheep in policy.agents_by_type[Sheep]:
    sheep.p_reproduce = 0.05
policy.run_for(100)
```

That is still one run, so repeat it with other seeds before you draw conclusions.

## What can still happen?

To see how much is still open, give every copy new random numbers:

```{code-cell} ipython3
import numpy as np

def reseed(model, seed):
    new = np.random.default_rng(seed)
    model.random.seed(int(new.integers(2**63)))
    model.rng.bit_generator.state = new.bit_generator.state

futures = []
for seed in range(5):
    future = copy.deepcopy(model)
    reseed(future, seed)
    future.run_for(100)
    futures.append(len(future.agents_by_type[Sheep]))
futures
```

Don't replace the generators, as in `future.random = random.Random(seed)`. Cells and agent sets would keep the old one, so copies can turn out the same without an error.

## What to watch out for

- **Don't pick the best copy afterwards.** If you try three policies on copies and keep the best one for each run, you use knowledge of the future that nobody has when they decide. Choose with a rule that only uses what is known at that moment, and test it with other seeds.
- **Schedule methods, not local functions that use the model.** A function defined inside another one still refers to the original model, so in a copy it changes the original. A method, such as `model.schedule_event(model.start_policy, at=50)`, works on the copy.
- **Don't copy halfway through a step.** The agents that haven't acted yet skip that step in the copy.
- **Keep a `Recorder` as an attribute of the model.** Otherwise the data of the copy isn't recorded.
- **A `RecursionError`** can occur if many agents refer to each other. Raise the limit with `sys.setrecursionlimit` before you copy.
