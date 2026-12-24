"""runner for global performance benchmarks."""

import cProfile
import gc
import os
import pickle
import sys
import time

# making sure we use this version of mesa and not one
# also installed in site_packages or so.
sys.path.insert(0, os.path.abspath(".."))

from configurations import configurations


# Generic function to initialize and run a model
def run_model(model_class, steps, scenario):
    """Run model for given scenario.

    Args:
        model_class: a model class
        steps: number of steps to run the model
        scenario: Scenario instance with model parameters

    Returns:
        startup time and run time
    """
    # Explicitly collect garbage before the run to ensure a clean memory state
    gc.collect()

    # Disable GC during timed runs to avoid random slowdowns
    gc.disable()
    start_init = time.perf_counter()
    model = model_class(scenario=scenario)

    end_init_start_run = time.perf_counter()

    model.run_for(steps)

    end_run = time.perf_counter()
    gc.enable()  # Re-enable GC after benchmarking

    # Clean up to avoid memory leaks
    model.remove_all_agents()

    # Force a final collection to reclaim memory before the next iteration
    gc.collect()
    return (end_init_start_run - start_init), (end_run - end_init_start_run)


def count_calls(model_class, steps, scenario):
    """Count the function calls of a run.

    Times differ between two runs of the same code, but the number of calls doesn't.
    So if it differs between two versions of Mesa, the code does something else. That
    doesn't have to be slower: new random draws, for example, give a different model.
    The same number doesn't mean the same speed either, because the time inside NumPy
    isn't visible in it.

    Args:
        model_class: a model class
        steps: number of steps to run the model
        scenario: Scenario instance with model parameters

    Returns:
        number of calls during the startup and during the run
    """
    startup, run = cProfile.Profile(), cProfile.Profile()

    # As in run_model, so that cleaning up an earlier model isn't counted
    gc.collect()
    gc.disable()
    model = startup.runcall(model_class, scenario=scenario)
    run.runcall(model.run_for, steps)
    gc.enable()
    model.remove_all_agents()
    gc.collect()

    return tuple(
        sum(entry.callcount for entry in profile.getstats())
        for profile in (startup, run)
    )


# Function to run experiments and save the fastest iteration for each scenario
def run_experiments(model_class, config):
    """Run performance benchmarks.

    Args:
        model_class: the model class to use for the benchmark
        config: the benchmark configuration

    """
    init_times = []
    run_times = []

    steps = config["steps"]

    for scenario in config["scenario"].spawn_replications(config["replications"]):
        fastest_init = float("inf")
        fastest_run = float("inf")

        # Warm-up: run 3 times before starting measurement
        # This eliminates cold start penalty
        for _ in range(3):
            run_model(model_class, steps, scenario)

        # Actual measured iterations
        for _ in range(config["iterations"]):
            init_time, run_time = run_model(model_class, steps, scenario)
            if init_time < fastest_init:
                fastest_init = init_time
            if run_time < fastest_run:
                fastest_run = run_time
        init_times.append(fastest_init)
        run_times.append(fastest_run)

    return init_times, run_times, count_calls(model_class, steps, scenario)


print(f"{time.strftime('%H:%M:%S', time.localtime())} starting benchmarks.")
results_dict = {}
for model, model_config in configurations.items():
    for size, config in model_config.items():
        results = run_experiments(model, config)

        mean_init = sum(results[0]) / len(results[0])
        mean_run = sum(results[1]) / len(results[1])

        print(
            f"{time.strftime('%H:%M:%S', time.localtime())} {model.__name__:<14} ({size}) timings: Init {mean_init:.5f} s; Run {mean_run:.4f} s"
        )

        results_dict[model, size] = results

# Change this name to anything you like
save_name = "timings"

i = 1
while os.path.exists(f"{save_name}_{i}.pickle"):
    i += 1

with open(f"{save_name}_{i}.pickle", "wb") as handle:
    pickle.dump(results_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)

print(f"Done benchmarking. Saved results to {save_name}_{i}.pickle.")
