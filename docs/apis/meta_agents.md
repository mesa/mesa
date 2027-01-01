# Meta-agents

Meta-agents are agents composed of other agents, allowing you to build models
with emergent, multi-level complexity. A built-in membership manager tracks the
network edges and nested relationships between all agents.

To aid in the development of complex simulations, the meta-agent module
includes features for intuitive use, management, and exploration:

- create groups of agents
- add and remove members
- look up who belongs to a group and which groups an agent belongs to
- walk nested levels (`at_level`)
- deactivate or dissolve a group
- find candidate groups (`find_combinations`)

```
        model.meta_agents
       (membership manager)
                |
   create, add_member, remove_member
                |
     memberships (agent → group)
                |
  members_of / groups_of / at_level
                |
         deactivate / dissolve
```

The manager adds generated classes, groups by name and nested levels to
[`Memberships`](memberships). If your groups are ordinary agents with a class of
their own, you only need `Memberships`. To use both in one model, pass the
memberships you have: `MetaAgents(model, memberships)`.

Install the membership manager on the model, then create groups and change
memberships only through `model.meta_agents`.

```python
from mesa import Agent, Model
from mesa.experimental.meta_agents import MetaAgents

model = Model()
model.meta_agents = MetaAgents(model)

alice = Agent(model)
bob = Agent(model)
team = model.meta_agents.create("Team", [alice, bob])  # create a group of agents

model.meta_agents.add_member("Team", Agent(model))    # add members
model.meta_agents.members_of("Team")                  # who belongs to a group
model.meta_agents.groups_of(alice)                    # which groups an agent belongs to
model.meta_agents.query_memberships(alice)            # full membership snapshot for one entity
model.meta_agents.at_level(1, root=team)              # walk nested levels
model.meta_agents.dissolve(team)                      # dissolve a group
model.meta_agents.find_combinations([alice, bob], evaluation_func=score)  # candidate groups
```

Members passed to `create`, and both group and member passed to `add_member`,
must be registered agents; a group name is resolved to a live agent. Non-agent
values, such as a `unique_id`, raise `TypeError`; agents that are not registered
raise `ValueError`. `remove_member` also requires `Agent` values, but accepts
removed agents and removed group objects so cleanup stays idempotent. A removed
group can only be passed as an object; name lookup only searches live agents.

## Group creation and reuse

Groups are identified by their class name. `create` reuses an existing group
only when at least one of the given agents already belongs to a group with
that class name; the given agents are then added to it. Otherwise a new group
is created. Calling `create` again with the same name but no overlapping
members therefore creates a second, distinct group with the same name (which
makes name-based lookups such as `members_of("Team")` ambiguous). To force a
new group, use a unique class name (e.g., append a timestamp or UUID).

The group agent defaults to a plain `Agent` subclass; pass `mesa_agent_type`
to base it on a custom `Agent` subclass instead.

```python
team = model.meta_agents.create("Team", [alice, bob])

# reuse: alice is already in the group, so carol is added to the same team
team2 = model.meta_agents.create("Team", [carol, alice])
assert team is team2

# more explicit alternative:
model.meta_agents.add_member("Team", carol)

# same name, no overlapping members -> a second, distinct group
other_team = model.meta_agents.create("Team", [dave])
assert other_team is not team

# unique names force distinct groups
team_a = model.meta_agents.create("Team_2026_A", [alice])
team_b = model.meta_agents.create("Team_2026_B", [dave])
```

## Gating membership changes

Suppose a team has room for two members and the last member must stay.
Use `meta_methods` to give the team two methods that check these rules
before changing its membership. Each returns `True` if the membership
changed and `False` if the team declined the request.

```python
from mesa import Agent, Model
from mesa.experimental.meta_agents import MetaAgents


def request_join(self, agent):
    groups = self.model.meta_agents
    members = groups.members_of(self)
    if agent in members or len(members) >= self.capacity:
        return False
    groups.add_member(self, agent)
    return True


def request_leave(self, agent):
    groups = self.model.meta_agents
    members = groups.members_of(self)
    if agent not in members or len(members) == 1:
        return False
    groups.remove_member(self, agent)
    return True


model = Model(rng=42)
groups = MetaAgents(model)
alice, bob, carol = Agent(model), Agent(model), Agent(model)
team = groups.create(
    "Team",
    [alice],
    meta_attributes={"capacity": 2},
    meta_methods={"request_join": request_join, "request_leave": request_leave},
)

print(team.request_join(bob))     # True
print(team.request_join(carol))   # False: the team is full
print(team.request_leave(bob))    # True
print(team.request_leave(alice))  # False: Alice is the last member
print(team.request_join(carol))   # True: Bob's departure freed a spot
```

Use `team.request_join()` and `team.request_leave()` wherever these rules
apply. Calling `groups.add_member()` or `groups.remove_member()` directly
bypasses the team's checks.

## Removing memberships and groups

Alice is both a member and a leader of a squad that belongs to a team.

```python
from mesa import Agent, Model
from mesa.experimental.meta_agents import MetaAgents

model = Model(rng=42)
groups = MetaAgents(model)
alice = Agent(model)
squad = groups.create("Squad", [alice])
groups.add_member(squad, alice, relation="leader")
team = groups.create("Team", [squad])
```

Each of the following calls starts from the state preceding:

- `groups.remove_member(squad, alice, "leader")` removes only Alice's
  leadership role. She remains a member of the squad. The call returns a
  snapshot of Alice's remaining memberships.
- `groups.deactivate(squad)` removes both of Alice's roles in the squad
  and the squad's membership in the team. All three agents stay in the model.
- `groups.dissolve(squad)` removes the same memberships and also removes
  the squad from the model. Alice and the team stay in the model.
- `alice.remove()` removes Alice from the model. By default, this also
  clears her memberships. The squad stays in the team. Calling `squad.remove()`
  instead dissolves the squad. Both `remove()` calls return `None`.

Both `deactivate()` and `dissolve()` return a `MembershipView` showing the
squad's memberships **before** removal. A snapshot does not update when
memberships change. Use `groups.query_memberships(squad)` to see the
current memberships.

## API reference

```{eval-rst}
.. automodule:: mesa.experimental.meta_agents
   :members:
   :imported-members:
```
