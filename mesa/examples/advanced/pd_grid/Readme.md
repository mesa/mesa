# Demographic Prisoner's Dilemma on a Grid

## Summary

The Demographic Prisoner's Dilemma is a family of variants on the classic two-player [Prisoner's Dilemma]. The model consists of agents, each with a strategy of either Cooperate or Defect. Each agent's payoff is based on its strategy and the strategies of its spatial neighbors. After each step of the model, the agents adopt the strategy of their neighbor with the highest total score.

The model payoff table is:

|               | Cooperate | Defect|
|:-------------:|:---------:|:-----:|
| **Cooperate** | 1, 1      | 0, D  |
| **Defect**    | D, 0      | 0, 0  |

Where *D* is the defection bonus, generally set higher than 1. In these runs, the defection bonus is set to $D=1.4$. The [original NetLogo model](https://ccl.northwestern.edu/netlogo/models/Prisoner%27sDilemmaBasicEvolutionary) uses $D=1.59$, starts with two thirds of the agents cooperating instead of half, and scores each round separately instead of adding up the scores.

The Demographic Prisoner's Dilemma demonstrates how simple rules can lead to the emergence of widespread cooperation, despite the Defection strategy dominating each individual interaction game. However, it is also interesting for another reason: it is known to be sensitive to the activation regime employed in it. With the default regime, Simultaneous, cooperation recovers after a sharp drop in the first steps and spreads over most of the grid. With Random activation it sometimes dies out within a few steps, and with Sequential activation it often does.

## How to Run

Install Mesa with the recommended dependencies, following the [installation instructions](https://mesa.readthedocs.io/latest/#installation-options). Then run the example from this folder:

```bash
solara run app.py
```

Open the displayed local URL in your browser.

## Files

* ``agents.py``: contains the agent class.
* ``model.py``: contains the model class and its scenario; the scenario's ``activation_order`` determines in which order agents are activated: Sequential, Random or Simultaneous.
* ``app.py``: contains the interactive visualization server.
* ``analysis.ipynb``: Jupyter Notebook for running the scheduling experiment. This runs the model three times, one for each activation type, and demonstrates how the activation regime drives the model to different outcomes.

## Further Reading

This model is adapted from:

Wilensky, U. (2002). NetLogo Prisoner's Dilemma Basic Evolutionary model. https://ccl.northwestern.edu/netlogo/models/Prisoner%27sDilemmaBasicEvolutionary. Center for Connected Learning and Computer-Based Modeling, Northwestern University, Evanston, IL.

The Demographic Prisoner's Dilemma originates from:

[Epstein, J. Zones of Cooperation in Demographic Prisoner's Dilemma. 1998.](http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.8.8629&rep=rep1&type=pdf)
