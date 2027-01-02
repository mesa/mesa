# Build your own viewer

A viewer shows runs of a model. Mesa runs the model and gives you the data of each moment, so a viewer only draws. You can write it in Python, or as a web page in JavaScript.

## 1. Say what can be seen

A viewer sees the states in `model.states`. Add them in the model, or in a function if you don't want to change the model:

```python
from mesa.examples.basic.boltzmann_wealth_model.model import BoltzmannWealth
from mesa.experimental.runs import Run

def watch(model):
    model.states.track_model("economy", ["gini"])                     # attributes of the model
    model.states.track_agents(model.agents, "people", ["wealth"])     # a row per agent
```

To draw a space, a viewer also needs to know where the agents are. For now, give the agents properties `x` and `y` and track those. A state for this is discussed in [#5410](https://github.com/mesa/mesa/issues/5410).

Fields are names of attributes, and each value is a number, text, True or False, an Enum member or None. The first value sets the type of a column. If a column starts with whole numbers and gets fractions later, add `schema={"wealth": float}`.

## 2. Get a run

```python
run = Run(BoltzmannWealth, {"n": 50}, seed=1, watch=watch)
run[20]["people"].to_pandas()     # the moment after 20 time units
```

A run is a sequence of frames, computed when you ask for them. `run[5]` after `run[20]` is just a look back.

The parameters, the seed and the changes are the *recipe* of a run: the same recipe always gives the same run. So don't step, reset or change a model yourself. Ask for another run:

```python
run.but(seed=2)                                  # another seed
run.but(params={"n": 100})                       # another parameter
run.but(changes=[(10, "stop", None)])            # model.stop() at time 10
```

The name in a change is that of a method, which is called, or of another attribute, which gets the value. For example, `(10, "enable_trade", False)` turns off trade in the Sugarscape example. A change happens after everything else at its time. Frame 10 shows it, and the frames before it are the same as without it. Use None as the value for a method without arguments.

## 3. Outside Python

`run.to_lines(stop=101)` gives the run as text, with a JSON object on each line. Save it in a file, or let a web server send it while the model runs:

```python
Path("run.jsonl").write_text("\n".join(run.to_lines(stop=101)))
```

```
{"run":1,"model":"BoltzmannWealth","parameters":{"n":{"default":100,"type":"int"}},"params":{"n":50},"seed":1,"changes":[]}
{"time":0,"economy":{"gini":[0.0]},"people":{"unique_id":[1,2],"wealth":[1,1]}}
{"time":1,"economy":{"gini":[0.5]},"people":{"unique_id":[1,2],"wealth":[0,2]}}
{"ended":"stopped"}
```

- The first line describes the run and all parameters.
- Then there is a line per frame, with all its data.
- If the model stopped or failed, there are fewer frames than you asked for, and the last line is `{"ended":"stopped"}` or `{"error":"..."}`. Show an error, because the run looks complete without it.

```js
const text = await (await fetch("run.jsonl")).text();
const lines = text.trim().split("\n").map((text) => JSON.parse(text));
const about = lines.find((line) => "run" in line);
const frames = lines.filter((line) => "time" in line);
const error = lines.find((line) => "error" in line);
```

## Good to know

- `changes` is a list. To change something again later in a run, add to the list.
- Answers can arrive in another order than you asked. Ignore an answer if a newer run was asked for.
- One run can mislead. Show other seeds next to it: they are just other recipes.
- Keep the seed and the parameters visible, so that others can make the same run.
