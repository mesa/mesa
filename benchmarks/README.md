# Mesa Performance Benchmarks

The `/benchmarks` directory contains tools for benchmarking the Mesa library performance on the included example models. This allows to track and compare model initialisation time and runtime between different Mesa versions.

MESA uses several example base models for benchmarking performance (BoltzmannWealth, Schelling, BoidFlockers, WolfSheep, and MultiLevelAlliance) by calculating the initialization time and run time for each of these models. These example models can be found in the `/mesa/examples` directory.

## Available Files

- `configurations.py`: Contains model configurations for benchmarking
- `compare_timings.py`: Runs the benchmarks of two versions in turns, and compares them
- `global_benchmark.py`: Runs the benchmarks of one version
- `fingerprint.py`: Checks whether a change alters the seeded results of the examples

## How to Use


### 1. Benchmark Configuration

The `configurations.py` file defines which models to benchmark and their parameters. Each model has:

- `small` and `large` configurations for testing different scales
- Parameters for:
  - `seeds`: Number of different random seeds to use
  - `replications`: Number of times to repeat the benchmark for each seed
  - `steps`: Number of model steps to run
  - `parameters`: Model-specific parameters

### 2. Comparing Two Versions

Each version needs its own folder. With `git worktree` you can put main next to your branch:

```bash
pip install tabulate # if you don't have it yet
git worktree add ../mesa-main main
python benchmarks/compare_timings.py ../mesa-main .
```

Each version runs in five processes, which take turns. One process can be a few percent faster or slower than the next one for all of its runs, so the difference between two processes says little. The five differences together show how much a result can be off.

To see how much the times vary on your computer, compare a folder with itself.

#### What's being measured:

- **Initialization time**: How long it takes to create model instances
- **Run time**: How long it takes to run the model for the specified number of steps

The output will show:
- Percentage changes in initialization and run times
- 95% confidence intervals for the changes
- Emojis indicate performance changes:
  - 🟢 Faster performance (>3% improvement)
  - 🔴 Slower performance (>3% regression)
  - 🔵 Insignificant change (within ±3%)
- The change in the number of function calls

If all times are 🔵 and the number of calls is the same in all benchmarks, the pull request comment says so in one line, with the table folded under it.

> Some care is required in the interpretation since it only shows percentage changes and not the absolute changes. The init times in general are tiny so slower performance here is not necessarily as much of an issue.

### 3. Timing One Version

```bash
cd benchmarks
python global_benchmark.py
```

This prints the average times of each benchmark. All times are saved in `timings.pickle`, which isn't under git control.

## Seeded results of the examples

`fingerprint.py` runs every core example for 30 steps with `rng=42` and stores a short hash of the result: the model's time, its agents and their own attributes, the state of `model.random` and `model.rng`, and the model and agent data its `DataCollector` gathered, if it has one.

```bash
python fingerprint.py fingerprints_main.json            # on main
python fingerprint.py fingerprints_pr.json --compare fingerprints_main.json  # on your branch
```

The benchmark workflow runs it on main and on the pull request, on the same machine, and adds the examples whose results differ to its comment. No hashes are stored in the repository, so there's nothing to update when a change is meant to alter results. A change in an example's results is not wrong in itself, but it should be intended, and a change to a stable API's results needs a note in the migration guide.
