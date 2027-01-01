# Groups

A group, such as a firm, a household or a team, can be an ordinary agent with its own class, state and behavior. It keeps its members in `Members`. That's an `AgentSet` which agents leave when they are removed from the model. This is experimental, so it can still change.

```python
from mesa import Agent, Model
from mesa.experimental.groups import Members, groups_of


class Worker(Agent):
    output = 2


class Firm(Agent):
    def __init__(self, model, capital):
        super().__init__(model)
        self.capital = capital
        self.workers = Members(self)

    def step(self):
        self.capital += self.workers.agg("output", sum)


class Union(Agent):
    def __init__(self, model):
        super().__init__(model)
        self.people = Members(self)
        self.leaders = Members(self)


model = Model(rng=42)
firm, union = Firm(model, capital=10), Union(model)
alice, bob = Worker(model), Worker(model)

firm.workers.add(alice)
firm.workers.add(bob)
union.people.add(alice)     # an agent can be in several groups
union.leaders.add(alice)    # and have several roles in a group

groups_of(alice)            # [firm, union]

firm.workers.remove(bob)    # Bob leaves the firm
firm.remove()               # Alice stays in the model, without a firm
```

A group can also be a member of another group, such as a team in a department.

`Members` has all the methods of an [`AgentSet`](agentset). Create it once, in the `__init__` of the group, and use `clear()` to empty it.

## Data about a member

You can store data that belongs to the membership itself, such as the hours someone works in a team. It's deleted when the member leaves.

```python
union.people.add(bob, {"hours": 8})
union.people.data(bob)["hours"] += 4
union.people.data(bob)      # {"hours": 12}
```

## Meta-agents

[Meta-agents](meta_agents) are another way to make groups, in which Mesa can generate the class of a group. The two are separate: `groups_of` doesn't find groups that were made with `MetaAgents`.

## API reference

```{eval-rst}
.. automodule:: mesa.experimental.groups
   :members: Members, groups_of
```
