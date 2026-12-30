# Alliance Formation Model (Meta-Agent Example)

## Summary

This model demonstrates Mesa's meta agent capability.

**Overview of meta agent:** Complex systems often have multiple levels of components. A city is not a single entity, but it is made of districts,neighborhoods, buildings, and people. A forest comprises an ecosystem of trees, plants, animals, and microorganisms. An organization is not one entity, but is made of departments, sub-departments, and people. A person is not a single entity, but it is made of micro biomes, organs and cells.

This reality is the motivation for meta-agents. It allows users to represent these multiple levels, where each level can have agents with sub-agents.

This model demonstrates Mesa's ability to dynamically create new classes of agents that are composed of existing agents. A meta-agent doesn't inherit functions or attributes from its sub-agents. Users give it the capabilities and attributes they want it to have. For example, if a user is doing a factory simulation with autonomous systems, each major component of that system can be a sub-agent of the overall robot agent. Or, if someone is doing a simulation of an organization, individuals can be part of different organizational units that are working for some purpose.

To provide a simple demonstration of this capability is an alliance formation model.

In this simulation n agents are created, who have two attributes (1) power and (2) position. Each attribute is a number between 0 and 1 over a gaussian distribution. In the first step, the model uses the [bilateral shapley value](https://en.wikipedia.org/wiki/Shapley_value) to find all pairs of agents that would both gain from an alliance. The pairs with the highest expected utility form an alliance first, and each agent joins at most one. Each alliance is a meta-agent with two members. In each following step, the newest meta-agents pair up in the same way and create a new hierarchy level, until no new pair can form. In this visualization of this model a new meta-agent hierarchy will be a larger node and a new color.

A membership manager (`model.meta_agents`) tracks who belongs to which alliance, including overlapping and nested groups.


## Files

- `model.py`: Contains the creation of agents, the network and the logic for forming alliances.
- `agents.py`: Contains the agent class, which only holds attributes.
- `app.py`: Contains the code for the interactive Solara visualization.

## Further Reading

The meta-agents this model uses to form alliances are described in the [meta-agents API documentation](https://mesa.readthedocs.io/latest/apis/meta_agents.html).

An example of the bilateral shapley value in another model:
[Techno-Social Energy Infrastructure Siting: Sustainable Energy Modeling Programming (SEMPro)](https://www.jasss.org/16/3/6.html)


## How to Run

Install Mesa with the recommended dependencies, following the [installation instructions](https://mesa.readthedocs.io/latest/#installation-options). Then run the example from this folder:

```bash
solara run app.py
```

Open the displayed local URL in your browser.
