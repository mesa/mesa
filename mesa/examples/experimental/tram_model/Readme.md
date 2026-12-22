# Tram Route Model

A tram accelerates, coasts if there is enough room, brakes and waits at each station. At departure the tram calculates the duration of each phase and schedules its transitions with `Model.schedule_event`. The model step only collects data for the plots.

For a segment of length `d`, acceleration `a` and braking magnitude `b`, the maximum speed that leaves enough room to stop is `sqrt(2d / (1/a + 1/b))`. The tram uses the lower of this speed and its cruise speed. On short segments it goes straight from accelerating to braking.

During each phase acceleration is constant. The tram calculates speed from the elapsed time and position from the average of the initial and current speeds. This lets the model sample motion between events at any time.

## How to Run

Install Mesa with the recommended dependencies, following the [installation instructions](https://mesa.readthedocs.io/latest/#installation-options). Then run the example from this folder:

```bash
solara run app.py
```

Open the displayed local URL in your browser.

To run the model without visualization and print the collected trace:

```
python model.py
```

## Files

* ``model.py``: Contains the `TransitSystem` model class and its `TramScenario`.
* ``agents.py``: Contains the `Tram` agent class, its motion and scheduled events.
* ``app.py``: Code for the interactive visualization.
* ``utils.py``: Palette and matplotlib drawing helpers used by ``app.py``.
