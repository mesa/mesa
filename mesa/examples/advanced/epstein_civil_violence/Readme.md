# Epstein Civil Violence Model

## Summary

This model is based on Joshua Epstein's simulation of how civil unrest grows and is suppressed. Citizen agents wander the grid randomly, and are endowed with individual risk aversion and hardship levels; there is also a universal regime legitimacy value. There are also Cop agents, who work on behalf of the regime. Cops arrest Citizens who are actively rebelling; Citizens decide whether to rebel based on their hardship and the regime legitimacy, and their perceived probability of arrest.

The model generates mass uprising as self-reinforcing processes: if enough agents are rebelling, the probability of any individual agent being arrested is reduced, making more agents more likely to join the uprising. However, the more rebelling Citizens the Cops arrest, the less likely additional agents become to join.

## How to Run

Install Mesa with the recommended dependencies, following the [installation instructions](https://mesa.readthedocs.io/latest/#installation-options). Then run the example from this folder:

```bash
solara run app.py
```

Open the displayed local URL in your browser.



## Files

* ``model.py``: Core model code.
* ``agents.py``: Agent classes.
* ``app.py``: Sets up the interactive visualization.
* ``Epstein Civil Violence.ipynb``: Jupyter notebook conducting some preliminary analysis of the model.

## Difference from the paper

A citizen estimates the probability of being arrested from the ratio of cops to active citizens in its vision, counting itself as active. Epstein (2002) doesn't round this ratio, but then there are no outbursts. This example rounds it down, as NetLogo's Rebellion model does, so citizens no longer fear arrest once there are more actives than cops.

Where citizens stop fearing arrest is a modelling choice: with rounding down it is below a ratio of 1, while Fonoberova et al. use 1/4. For more on this equation, see:

* [Fonoberova, M. et al. (2012). Nonlinear Dynamics of Crime and Violence in Urban Settings. Journal of Artificial Societies and Social Simulation, 15(1), 2.](https://www.jasss.org/15/1/2.html)
* [Lemos, C., Lopes, R. J. and Coelho, H. (2014). An agent-based model of civil violence with imprisonment delay and legitimacy feedback. Second World Conference on Complex Systems.](https://doi.org/10.1109/ICoCS.2014.7060998)
* [Thron, C. and Jackson, E. (2015). Practicality of Agent-Based Modeling of Civil Violence: an Assessment.](https://arxiv.org/abs/1501.05838)

## Further Reading

This model is based adapted from:

[Epstein, J. “Modeling civil violence: An agent-based computational approach”, Proceedings of the National Academy of Sciences, Vol. 99, Suppl. 3, May 14, 2002](https://doi.org/10.1073/pnas.092080199)

A similar model is also included with NetLogo:

Wilensky, U. (2004). NetLogo Rebellion model. http://ccl.northwestern.edu/netlogo/models/Rebellion. Center for Connected Learning and Computer-Based Modeling, Northwestern University, Evanston, IL.
