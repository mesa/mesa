---
file_format: mystnb
kernelspec:
  name: python3
---

# Copying a running model

Sometimes you want to go on from the same moment in different ways, for example to try a policy from the moment it becomes necessary. The simplest way is to run the model again with the same seed, and let the policy start at another moment. If that takes too long, you can copy the model halfway through a run with `copy.deepcopy`, and let both go on.

Mesa's own components support `copy.deepcopy` between runs, so after `run_for` or `run_until` has returned, unless their documentation says otherwise. For experimental features we try, but it can break. `pickle` is not covered.

Whether your whole model copies correctly also depends on your own code, and mistakes often give no error. So check it once: run only the copy, and see that the original hasn't changed. Then run the original equally far, and see that both are the same. Run both to the end, or at least past the last event that you planned, because a mistake in a policy at time 50 doesn't show at time 25.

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
def reseed(model, seed):
    model.random.seed(seed)
    bits = model.rng.bit_generator
    bits.state = type(bits)(seed).state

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
- **Use methods, not lambdas or local functions that use the model.** Those still refer to the original model, so in a copy they change the original. A method, such as in `model.schedule_event(model.start_policy, at=50)`, works on the copy.
- **Use `mesa.utils.WeakRef` instead of `weakref.ref`.** A `weakref.ref` to an agent still points to the agent in the original model.
- **Keep agents in the model, not in a global variable.** A global list isn't copied, so the copy uses the agents of the original.
- **New random numbers don't change what was already drawn.** An event that is already scheduled happens at the same time in every copy. An agent or space with its own generator also needs new numbers, and so do generators made with `model.rng.spawn()`, even if you make them after reseeding. If all copies end the same, your model may have drawn everything at the start. Then draw the values that are still unknown again in each copy.
- **Don't copy halfway through a step.** The agents that haven't acted yet skip that step in the copy.
- **Keep a `Recorder` as an attribute of the model.** Otherwise the data of the copy isn't recorded. Don't copy a model that records to a file or database: both would write to the same file, and a `SQLRecorder` can't be copied.
- **A `RecursionError`** can occur if many agents refer to each other. Raise the limit with `sys.setrecursionlimit` before you copy.
