---
file_format: mystnb
kernelspec:
  name: python3
---

# Choosing a time step and an update order

In a model with ticks, you make two choices that can change your results: how much time one tick stands for, and what agents see of each other within a tick. No choice is right for every model. This page helps you to choose, and to test whether it matters for yours.

It probably does if your agents react to each other, compete for the same thing, or move far enough in one tick to miss each other. If agents don't interact within a tick, the order doesn't matter.

## What does one tick stand for?

By default, Mesa runs `step()` once per unit of time. What that unit means is up to you.

- **A round that really exists**, such as a season, a school day or a turn in a game. Then the tick is part of what you model, and there's no reason to make it shorter.
- **A slice of time that really is continuous**, such as a minute in which people walk around. Then the tick is an approximation, and a shorter one should give about the same result. If it doesn't, your tick is too long.

For agents that move, compare how far they go in one tick with the distance at which they notice each other. If they go further than that, they can pass each other unnoticed.

## What do agents see of each other?

| Order | An agent sees | In Mesa |
|---|---|---|
| In turn | What agents before it did in this tick | `agents.shuffle_do("step")` |
| All at once | Everyone as they were at the start of the tick | `agents.do("decide")`, then `agents.do("act")` |
| In stages | What everyone did in the earlier stages, and what agents before it did in this one | `agents.shuffle_do("move")`, then `agents.shuffle_do("eat")` |

- **In turn** fits agents that act at different moments and notice what others just did. With `do` instead of `shuffle_do`, the same agent always goes first. Use that if there's a real order, such as a queue.
- **All at once** fits agents that decide without knowing what the others are doing, such as with sealed bids. If two agents can want the same thing, such as an empty cell, you also need a rule for who gets it.
- **In stages** fits processes that follow each other for everyone, such as first moving and then eating.

## Test it

This model has an illness that spreads between friends. Both the order and the tick are parameters:

```{code-cell} ipython3
import numpy as np

from mesa import Agent, Model
from mesa.time import Schedule


class Person(Agent):
    state = "healthy"

    def spread(self):
        for friend in self.friends:
            if friend.state == "healthy" and self.random.random() < self.model.infect:
                friend.state = "ill"

    def recover(self):
        if self.random.random() < self.model.recover:
            self.state = "recovered"

    def step(self):
        if self.state == "ill":
            self.spread()
            self.recover()


class Outbreak(Model):
    def __init__(self, order, tick, rng=None):
        super().__init__(rng=rng)
        self.order = order
        # The chances per day are 0.4 and 0.1. Convert them to chances per tick
        self.infect = 1 - (1 - 0.4) ** tick
        self.recover = 1 - (1 - 0.1) ** tick
        people = list(Person.create_agents(self, 200))
        for person in people:
            person.friends = self.random.sample(people, 4)
        for person in people[:5]:
            person.state = "ill"
        self.most_ill, self.peak_day = 0, 0
        self.schedule_recurring(self.advance, Schedule(interval=tick))

    def advance(self):
        if self.order == "in turn":
            self.agents.shuffle_do("step")
        else:
            ill = self.agents.select(lambda a: a.state == "ill")
            ill.do("spread")
            ill.do("recover")
        n_ill = len(self.agents.select(lambda a: a.state == "ill"))
        if n_ill > self.most_ill:
            self.most_ill, self.peak_day = n_ill, self.time
```

Two things are different from a model with a fixed tick:

- `advance` is scheduled with an interval, instead of using `step()`. Intervals such as 0.5 and 0.25 are exact. With 0.1 or 0.2, small rounding errors add up.
- Everything that happens per tick is converted. A chance `p` per day becomes `1 - (1 - p) ** tick`, and a speed is multiplied by `tick`. If you keep the same chances in a shorter tick, everything just happens faster.

Now run both orders with shorter and shorter ticks. Use many seeds, and look at the result that you care about. Here, that's the day on which most people are ill:

```{code-cell} ipython3
seeds = 50
for order in ("in turn", "all at once"):
    for tick in (1, 0.5, 0.25):
        days = []
        for seed in range(seeds):
            model = Outbreak(order, tick, rng=seed)
            model.run_for(30)
            days.append(model.peak_day)
        error = 1.96 * np.std(days, ddof=1) / seeds**0.5
        print(f"{order:11s}  tick {tick:<4}  day {np.mean(days):.1f} ± {error:.1f}")
```

The ± is a 95% confidence interval of the mean. Compare the differences with that: if they're about as small, you need more seeds to say anything. The same seed doesn't give the same luck in two versions, as they draw their random numbers in a different order.

With a tick of one day, the order changes the peak by two days: if people act in turn, someone who just became ill can infect others in the same tick. With shorter ticks, that matters less, and the two orders get closer. In turn, the result was already about right with a tick of one day. All at once, it wasn't.

So a shorter tick tells you two things: whether your tick is short enough, and which order was closer. That only works if the tick stands for continuous time. If one tick is a real round, the order is part of what you model, and you have to choose it.

### Check it without ticks

This model can also run without a tick. Then every infection and recovery is an [event](tutorials/3_event_scheduling) at its own moment. The time until it happens is drawn from an exponential distribution, with the same chances per day:

```{code-cell} ipython3
from math import log


class EventPerson(Agent):
    state = "healthy"

    def fall_ill(self):
        if self.state != "healthy":
            return
        self.state = "ill"
        self.model.count_ill(1)
        days_ill = self.random.expovariate(-log(1 - 0.1))
        self.model.schedule_event(self.recover, after=days_ill)
        for friend in self.friends:
            delay = self.random.expovariate(-log(1 - 0.4))
            if delay < days_ill:
                self.model.schedule_event(friend.fall_ill, after=delay)

    def recover(self):
        self.state = "recovered"
        self.model.count_ill(-1)


class EventOutbreak(Model):
    def __init__(self, rng=None):
        super().__init__(rng=rng)
        self.n_ill, self.most_ill, self.peak_day = 0, 0, 0
        people = list(EventPerson.create_agents(self, 200))
        for person in people:
            person.friends = self.random.sample(people, 4)
        for person in people[:5]:
            person.fall_ill()

    def count_ill(self, change):
        self.n_ill += change
        if self.n_ill > self.most_ill:
            self.most_ill, self.peak_day = self.n_ill, self.time


days = []
for seed in range(seeds):
    model = EventOutbreak(rng=seed)
    model.run_for(30)
    days.append(model.peak_day)
error = 1.96 * np.std(days, ddof=1) / seeds**0.5
print(f"no ticks  day {np.mean(days):.1f} ± {error:.1f}")
```

There's no order and no tick to choose here, so this shows what both orders should get closer to. It confirms that acting in turn was about right with a tick of one day.

## What to do with the result

**Nothing changes.** Keep the simplest version, and write down what you tested.

**The tick matters.** If it stands for continuous time, you can:
- make it shorter, until the result stops changing. When you halve it, the change you see is about as large as the error that's left
- calculate what happens within a tick, such as how close two agents came
- [schedule events](tutorials/3_event_scheduling) at the moment things happen, instead of using ticks

**The order matters.** Choose the one that fits the process you're modelling, not the one that gives the nicest result. If you can't tell which one fits, show the results of both. How much they differ is then part of your uncertainty.

## It depends on the model

- **[Flocking](examples/basic/boid_flockers):** the order matters a little. After 150 steps, boids are 3.2 from the nearest one if they fly in turn, and 3.8 if they all decide first and then all move. With a tick of 0.25, that's 2.7 and 2.9.
- **[Schelling](examples/basic/schelling):** the order hardly matters. Agents end up with 83% similar neighbours, whether they judge their neighbourhood in turn or all at once.
- **[Prisoner's Dilemma](examples/advanced/pd_grid):** the order can decide whether cooperation survives at all. You can choose it in the example.

Others found the same variety:

- [Huberman and Glance (1993)](https://arxiv.org/abs/chao-dyn/9307017) showed that cooperation in a well-known model disappeared when agents no longer updated all at once.
- In a model of moving animals by [Strömbom et al. (2017)](https://arxiv.org/abs/1710.02484), groups going in one direction only formed if they did *not* update all at once. That was with a weak attraction between animals. With a somewhat stronger one, the order hardly mattered.
- [Mancy et al. (2013)](https://doi.org/10.1016/j.ecolmodel.2013.03.013) simulated competing species, and found that the time step and the update order can change which one wins.
- [Radax and Rengs (2010)](https://arxiv.org/abs/1008.0941) compared activation orders in two classic models, and conclude that there's no solution that fits all.

## What to report

Readers can't repeat your model without this. The [ODD protocol](https://www.jasss.org/23/2/7.html), a common format to describe agent-based models, asks for it too:

- how much time one tick stands for
- in which order agents act, and when others see the changes
- why you chose that
- what happened when you tried another order and a shorter tick
