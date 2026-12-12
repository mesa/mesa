# Schelling Segregation Model

## Summary

The Schelling segregation model is a classic agent-based model, demonstrating how even a mild preference for similar neighbors can lead to a much higher degree of segregation than we would intuitively expect. The model consists of agents on a square grid, where each grid cell can contain at most one agent. Agents come in two colors: orange and blue. They are happy if the fraction of their occupied neighboring cells containing agents of the same color meets or exceeds the homophily threshold, and unhappy otherwise. Unhappy agents will pick a random empty cell to move to each step, until they are happy. The model keeps running until there are no unhappy agents.

By default, the homophily threshold is 0.4, meaning at least 40% of an agent's neighbors must be of the same color. Empty neighboring cells are excluded from this calculation. For example, an agent with two similar neighbors out of four is happy, whereas an agent with three similar neighbors out of eight is unhappy. Agents without neighbors have a similarity fraction of zero. Even this relatively mild preference can lead to a high degree of segregation.

## How to Run

Install Mesa with the recommended dependencies, following the [installation instructions](https://mesa.readthedocs.io/latest/#installation-options). Then run the example from this folder:

```bash
solara run app.py
```

Open the displayed local URL in your browser.


## Files

* ``model.py``: Contains the Schelling model class
*  ``agents.py``: Contains the Schelling agent class
* ``app.py``: Code for the interactive visualization.
* ``analysis.ipynb``: Notebook demonstrating how to run experiments and parameter sweeps on the model.

## Further Reading

Schelling's original paper describing the model:

[Schelling, Thomas C. Dynamic Models of Segregation. Journal of Mathematical Sociology. 1971, Vol. 1, pp 143-186.](https://www.stat.berkeley.edu/~aldous/157/Papers/Schelling_Seg_Models.pdf)

An interactive, browser-based explanation and implementation:

[Parable of the Polygons](http://ncase.me/polygons/), by Vi Hart and Nicky Case.
