# Memberships

A group, such as a firm, a household or a team, can be an ordinary agent with its own class, state and behavior. `Memberships` keeps track of who is in it. It's experimental, so it can still change.

```python
from mesa import Agent, Model
from mesa.experimental.memberships import Memberships


class Worker(Agent):
    output = 2


class Firm(Agent):
    def __init__(self, model, capital):
        super().__init__(model)
        self.capital = capital

    @property
    def workers(self):
        return self.model.memberships.members_of(self)

    def step(self):
        self.capital += self.workers.agg("output", sum)


model = Model(rng=42)
model.memberships = Memberships(model)
firm, union, holding = Firm(model, capital=10), Agent(model), Agent(model)
alice, bob = Worker(model), Worker(model)

model.memberships.add_member(group=firm, member=alice)
model.memberships.add_member(group=firm, member=bob)
model.memberships.add_member(group=union, member=alice)  # an agent can be in several groups
model.memberships.add_member(group=holding, member=firm)  # and a group can be in a group

model.memberships.members_of(firm)  # an AgentSet with Alice and Bob
model.memberships.groups_of(alice)  # an AgentSet with the firm and the union

model.memberships.remove_member(group=union, member=alice)
firm.remove()  # Alice and Bob stay, without a firm
```

An agent or group that you remove from the model also loses its memberships.

## Relations

A relation tells what an agent is in a group. The default is `"member"`. An agent can have several relations with the same group, and you can ask for one of them:

```python
memberships.add_member(group=team, member=alice)
memberships.add_member(group=team, member=alice, relation="leader")
memberships.members_of(team, "leader")

memberships.remove_member(group=team, member=alice, relation="leader")  # Alice is still a member
memberships.remove_member(group=team, member=alice)  # Alice leaves the team
```

A relation can be any hashable object, so it can also hold data that belongs to the membership itself. `query_memberships` gives each membership of an agent or group, with its relation:

```python
class Job:
    def __init__(self, hours):
        self.hours = hours


memberships.add_member(group=team, member=bob, relation=Job(hours=8))
sum(edge.relation.hours for edge in memberships.query_memberships(team))
```

To let Mesa generate the class of a group, see [Meta-agents](meta_agents).

## API reference

```{eval-rst}
.. automodule:: mesa.experimental.memberships
   :members:
```
