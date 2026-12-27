"""Combine the Highlights of a release with the release notes GitHub generates.

Writes the text of the draft release to a file, and the same notes to HISTORY.md.
Run it again when a PR is merged, or after changing a label, a PR title or the
Highlights: it replaces the notes it wrote before. Needs the GitHub CLI (`gh`).
See docs/development/maintainers.md for how to use it.
"""

import argparse
import datetime
import json
import re
import subprocess
from pathlib import Path

REPO = "mesa/mesa"
ROOT = Path(__file__).parents[2]


def run(*command: str) -> str:
    """Run a command in the repository and return its output."""
    return subprocess.run(
        command, cwd=ROOT, check=True, stdout=subprocess.PIPE, encoding="utf-8"
    ).stdout


def generate_notes(tag: str, previous: str, sha: str, exclude: set[int]) -> str:
    """Let GitHub generate the notes, and leave out the excluded PRs."""
    fields = {
        "tag_name": tag,
        "previous_tag_name": previous,
        "target_commitish": sha,
    }
    args = [arg for key, value in fields.items() for arg in ("-f", f"{key}={value}")]
    url = f"repos/{REPO}/releases/generate-notes"
    notes = json.loads(run("gh", "api", url, *args))["body"].replace("\r\n", "\n")
    notes = re.sub(r"<!--.*?-->\s*", "", notes, flags=re.DOTALL)
    # Both PRs and new contributors are lines that end with the link of a PR
    return "\n".join(
        line
        for line in notes.strip().split("\n")
        if not ((pr := re.search(r"/pull/(\d+)$", line)) and int(pr[1]) in exclude)
    )


def merged_prs(previous: str, sha: str) -> dict[int, str]:
    """Return the number and title of the PRs merged between two commits."""
    commits = set(run("git", "rev-list", f"{previous}..{sha}").split())
    since = run("git", "log", "-1", "--format=%cs", previous).strip()
    fields = "number,title,mergeCommit"
    search = ["--state", "merged", "--search", f"merged:>={since}", "--limit", "1000"]
    prs = json.loads(run("gh", "pr", "list", "--repo", REPO, *search, "--json", fields))
    return {
        pr["number"]: pr["title"]
        for pr in prs
        if pr["mergeCommit"] and pr["mergeCommit"]["oid"] in commits
    }


def update_history(version: str, date: str, notes: str) -> None:
    """Add the notes to HISTORY.md, or replace them if the version is in there."""
    path = ROOT / "HISTORY.md"
    history = path.read_text(encoding="utf-8")
    notes = re.sub(rf"https://github\.com/{REPO}/pull/(\d+)", r"#\1", notes)
    release = r"^# v?\d+\.\d"
    old = rf"^# {re.escape(version)} \(.*?(?={release})"
    history = re.sub(old, "", history, flags=re.MULTILINE | re.DOTALL)
    start = re.search(release, history, flags=re.MULTILINE).start()
    history = f"{history[:start]}# {version} ({date})\n{notes}\n{history[start:]}"
    path.write_text(history, encoding="utf-8", newline="\n")


def main() -> None:
    """Write the notes and report PRs that may be missing."""
    today = datetime.datetime.now().astimezone().date().isoformat()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tag", help="tag of the new release, such as v4.0.0a3")
    parser.add_argument("previous", help="tag of the previous release on the branch")
    parser.add_argument("highlights", type=Path, help="file with the Highlights")
    parser.add_argument("--target", default="main", help="branch or commit to release")
    parser.add_argument("--date", default=today, help="release date (default: today)")
    parser.add_argument("--output", type=Path, default=Path("release_notes.md"))
    parser.add_argument(
        "--exclude", type=int, nargs="+", default=[], help="PRs to leave out"
    )
    args = parser.parse_args()

    highlights = args.highlights.read_text(encoding="utf-8").strip()
    sha = run("gh", "api", f"repos/{REPO}/commits/{args.target}", "-q", ".sha").strip()
    generated = generate_notes(args.tag, args.previous, sha, set(args.exclude))
    merged = merged_prs(args.previous, sha)

    notes = f"{highlights}\n\n{generated}\n"
    args.output.write_text(notes, encoding="utf-8", newline="\n")
    update_history(args.tag.removeprefix("v"), args.date, notes)

    changes = generated.split("## New Contributors")[0]
    listed = {int(n) for n in re.findall(r"/pull/(\d+)$", changes, flags=re.MULTILINE)}
    print(f"{len(listed)} PRs up to {sha[:8]}, in {args.output} and HISTORY.md")
    print("Merged, but not in the notes:")
    for number in sorted(merged.keys() - listed):
        print(f"  #{number} {merged[number]}")
    print("In the Highlights, but not in the notes:")
    for number in sorted({int(n) for n in re.findall(r"#(\d+)", highlights)} - listed):
        print(f"  #{number}")


if __name__ == "__main__":
    main()
