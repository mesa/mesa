# Sugarscape Constant Growback Model with Traders

## Summary

This is Epstein & Axtell's Sugarscape model with Traders, a detailed description is in
<!-- vale Google.WordList = NO -->
Chapter four of *Growing Artificial Societies: Social Science from the Bottom Up (1996)*.
<!-- vale Google.WordList = YES -->
The model shows an emergent price equilibrium can happen via a decentralized dynamics.
The *Price Spread* plot next to the map shows this: it is the standard deviation of the logarithm of all trade prices in a step, and after a rise in the first steps it falls as the traders' prices converge.

This code generally matches the code in the Complexity Explorer Tutorial, but in `.py` instead of `.ipynb` format.

### Traders and resources

- **Resources**: Sugar and spice grow back by one unit per time step up to each cell's maximum.
  The interactive view shows the sugar layer in blue and the spice layer in red.
- **Traders**: Trader agents have the following attributes: (1) metabolism for sugar, (2) metabolism for spice, (3) vision,
  (4) initial sugar endowment and (5) initial spice endowment. They traverse the landscape harvesting sugar and spice and
trading with other agents. If they run out of sugar or spice then they are removed from the model. (black circle if you do the interactive run)

The trader agents traverse the landscape according to rule **M**:
- Look out as far as vision permits in the four principal lattice directions and identify the unoccupied site(s).
- Considering only unoccupied sites find the nearest position that produces the most welfare using the Cobb-Douglas function.
- Move to the new position
- Collect all the resources (sugar and spice) at that location
(Epstein and Axtell, 1996, p. 99)

The traders trade according to rule **T**:
- Agents and potential trade partner compute their marginal rates of substitution (MRS), if they are equal *end*.
- Exchange resources, with spice flowing from the agent with the higher MRS to the agent with the lower MRS and sugar
flowing the opposite direction.
- The price (p) is calculated by taking the geometric mean of the agents' MRS.
- If p > 1 then p units of spice are traded for 1 unit of sugar; if p < 1 then 1/p units of sugar for 1 unit of spice
- The trade occurs if it will (a) make both agents better off (increases MRS) and (b) does not cause the agents' MRS to
cross over one another otherwise *end*.
- This process then repeats until an *end* condition is met.
(Epstein and Axtell, 1996, p. 105)

The model demonstrates several Mesa concepts and features:
 - OrthogonalVonNeumannGrid
 - Property layers for sugar and spice
 - Dynamically removing agents from the grid and the model when they die
 - Data Collection at the model and agent level
 - custom Solara visualization with an Altair-rendered space and Matplotlib plots


## How to Run

Install Mesa with the recommended dependencies, following the [installation instructions](https://mesa.readthedocs.io/latest/#installation-options). Then run the example from this folder:

```bash
solara run app.py
```

Open the displayed local URL in your browser.


## Files

* `model.py`: The Sugarscape Constant Growback with Traders model.
* `agents.py`: Defines the Trader agent class. Sugar and spice are property layers of the grid, see `model.py`.
* `app.py`: Runs a visualization server via Solara (`solara run app.py`).
* `sugar-map.txt`: Provides sugar and spice landscape in raster type format.

## Further Reading

- [Growing Artificial Societies](https://mitpress.mit.edu/9780262550253/growing-artificial-societies/)
- [Complexity Explorer Sugarscape with Traders Tutorial](https://www.complexityexplorer.org/courses/172-agent-based-models-with-python-an-introduction-to-mesa)
