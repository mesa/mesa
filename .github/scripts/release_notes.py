"""Combine the Highlights of a release with the release notes GitHub generates.

Writes the text of the draft release to release_notes.md, and the same notes to
HISTORY.md. Run it again when a PR is merged, or after changing a label, a PR title
or the Highlights: it replaces the notes it wrote before. Needs the GitHub CLI (`gh`).
"""

import argparse
import datetime
import json
import re
import subprocess
from pathlib import Path

REPO = "mesa/mesa"
ROOT = Path(__file__).parents[2]


def generate_notes(tag: str, previous: str, exclude: set[int]) -> str:
    """Let GitHub generate the notes, and leave out the excluded PRs."""
    command = ["gh", "api", f"repos/{REPO}/releases/generate-notes"]
    command += ["-f", f"tag_name={tag}", "-f", f"previous_tag_name={previous}"]
    command += ["-f", "target_commitish=main"]
    output = subprocess.run(
        command, check=True, stdout=subprocess.PIPE, encoding="utf-8"
    ).stdout
    notes = json.loads(output)["body"].replace("\r\n", "\n")
    notes = re.sub(r"<!--.*?-->\s*", "", notes, flags=re.DOTALL)
    # Both PRs and new contributors are lines that end with the link of a PR
    notes = "\n".join(
        line
        for line in notes.strip().split("\n")
        if not ((pr := re.search(r"/pull/(\d+)$", line)) and int(pr[1]) in exclude)
    )
    # Drop headings with nothing left under them
    empty = r"^(### .*|## New Contributors)\n(?!\* )"
    return re.sub(empty, "", notes + "\n", flags=re.MULTILINE).strip()


def update_history(version: str, notes: str) -> None:
    """Add the notes to HISTORY.md, or replace them if the version is in there."""
    path = ROOT / "HISTORY.md"
    history = path.read_text(encoding="utf-8")
    notes = re.sub(rf"https://github\.com/{REPO}/pull/(\d+)", r"#\1", notes)
    date = datetime.datetime.now().astimezone().date()
    release = r"^# v?\d+\.\d"
    old = rf"^# {re.escape(version)} \(.*?(?={release})"
    history = re.sub(old, "", history, flags=re.MULTILINE | re.DOTALL)
    start = re.search(release, history, flags=re.MULTILINE).start()
    history = f"{history[:start]}# {version} ({date})\n{notes}\n{history[start:]}"
    path.write_text(history, encoding="utf-8", newline="\n")


def main() -> None:
    """Write the notes, and check the PRs in the Highlights."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tag", help="tag of the new release, such as v4.0.0a3")
    parser.add_argument("previous", help="tag of the previous release on main")
    parser.add_argument("highlights", type=Path, help="file with the Highlights")
    parser.add_argument(
        "--exclude", type=int, nargs="+", default=[], help="PRs to leave out"
    )
    args = parser.parse_args()

    highlights = args.highlights.read_text(encoding="utf-8").strip()
    generated = generate_notes(args.tag, args.previous, set(args.exclude))
    notes = f"{highlights}\n\n{generated}\n"
    Path("release_notes.md").write_text(notes, encoding="utf-8", newline="\n")
    update_history(args.tag.removeprefix("v"), notes)

    for number in sorted(set(re.findall(r"#(\d+)", highlights))):
        if not re.search(rf"/pull/{number}$", generated, flags=re.MULTILINE):
            print(f"#{number} is in the Highlights, but not in the generated notes")


if __name__ == "__main__":
    main()
