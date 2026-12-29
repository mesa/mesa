# Boids Flockers

## Summary

An implementation of Craig Reynolds's Boids flocker model. Agents (simulated birds) try to fly towards the average position of their neighbors and in the same direction as them, while maintaining a minimum distance. This produces flocking behavior.

This model tests Mesa's continuous space feature, and uses numpy arrays to represent vectors.

In each step, the boids look, turn and move one by one, so a boid sees some neighbors before their move and others after it. That's a modeling choice. If all boids first choose a direction and then all move, they end up a bit further apart. See [Choosing a time step and an update order](https://mesa.readthedocs.io/latest/time_and_order.html).

## How to Run

Install Mesa with the recommended dependencies, following the [installation instructions](https://mesa.readthedocs.io/latest/#installation-options). Then run the example from this folder:

```bash
solara run app.py
```

Open the displayed local URL in your browser.


## Files

* ``model.py``: Contains the Boid Model
* ``agents.py``: Contains the Boid agent
* ``app.py``: Solara based Visualization code.

## Further Reading

The following link can be visited for more information on the boid flockers model:
https://cs.stanford.edu/people/eroberts/courses/soco/projects/2008-09/modeling-natural-systems/boids.html
