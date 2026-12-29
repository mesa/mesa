"""Time two versions of Mesa in turns, and compare them.

    python compare_timings.py path/to/main path/to/branch

Each version runs in a few processes, which take turns. One process can be a few
percent faster or slower than the next one for all of its runs, so the difference
between two processes says little. The differences between a few pairs of processes
show how much a result can be off.
"""

import argparse
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PAIRS = 5


def time_in_turns(main, branch):
    """Run the benchmarks of two versions, with one process for each in every pair.

    Args:
        main: the folder of the first version
        branch: the folder of the second version

    Returns:
        for each version, a list with the results of each of its processes
    """
    runner = Path(__file__).resolve().with_name("global_benchmark.py")
    versions = [(main, []), (branch, [])]
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "timings.pickle"
        for pair in range(1, PAIRS + 1):
            # Change who goes first, in case the machine slowly gets faster or slower
            for folder, results in versions if pair % 2 else versions[::-1]:
                print(f"Pair {pair} of {PAIRS}: {folder}", file=sys.stderr)
                command = [sys.executable, runner, "--output", output]
                command += ["--part", str(pair), str(PAIRS)]
                cwd = Path(folder) / "benchmarks"
                subprocess.run(command, cwd=cwd, stdout=sys.stderr, check=True)
                results.append(pickle.loads(output.read_bytes()))  # noqa: S301
    return [results for _, results in versions]


def percentage_change(before, after):
    """Calculate the percentage change, and its 95% confidence interval.

    Args:
        before: the times of the first version, as a list for each process
        after: the times of the second version, as a list for each process

    Returns:
        float, mean, and lower and upper bound of confidence interval.
    """
    changes = [
        100 * np.mean(np.array(times_2) / np.array(times_1) - 1)
        for times_1, times_2 in zip(before, after)
    ]
    mean = np.mean(changes)
    margin = stats.t.ppf(0.975, len(changes) - 1) * stats.sem(changes)
    return mean, mean - margin, mean + margin


def performance_emoji(lower, upper):
    """Function to determine the emoji based on change and confidence interval."""
    if upper < -3:
        return "🟢"  # Emoji for faster performance
    elif lower > 3:
        return "🔴"  # Emoji for slower performance
    else:
        return "🔵"  # Emoji for insignificant change


def calls_summary(before, after):
    """Describe the change in the number of function calls."""
    return ", ".join(
        "same" if calls_1 == calls_2 else f"{100 * (calls_2 / calls_1 - 1):+.2f}%"
        for calls_1, calls_2 in zip(before, after)
    )


parser = argparse.ArgumentParser(description="Compare the speed of two versions.")
parser.add_argument("main", help="the folder of the version to compare with")
parser.add_argument("branch", help="the folder of the new version")
args = parser.parse_args()
before, after = time_in_turns(args.main, args.branch)

rows = []
for model, size in before[0]:
    row = {"Model": model, "Size": size}
    for i, column in enumerate(["Init time [95% CI]", "Run time [95% CI]"]):
        change, lower, upper = percentage_change(
            [results[model, size][i] for results in before],
            [results[model, size][i] for results in after],
        )
        emoji = performance_emoji(lower, upper)
        row[column] = f"{emoji} {change:+.1f}% [{lower:+.1f}%, {upper:+.1f}%]"
    # Only the first process counts the calls
    row["Calls (init, run)"] = calls_summary(
        before[0][model, size][2], after[0][model, size][2]
    )
    rows.append(row)

fold = not any(emoji in str(rows) for emoji in "🔴🟢") and all(
    row["Calls (init, run)"] == "same, same" for row in rows
)
if fold:
    print(
        "<details><summary>No significant change in the times, and the same function "
        "calls in all benchmarks.</summary>\n"
    )
print(pd.DataFrame(rows).to_markdown(index=False, tablefmt="github"))
print(
    "\n**Calls** is the change in the number of function calls. Two runs of the same code "
    "make exactly as many calls, so this shows small changes that the times can't. It "
    "doesn't measure speed: code can get faster or slower with the same number of calls, "
    "for example with a shorter loop or other NumPy code. And if a PR changes the random "
    "draws, the benchmark runs a different model, so the number can change a lot without "
    "the code being slower."
)
if fold:
    print("\n</details>")
