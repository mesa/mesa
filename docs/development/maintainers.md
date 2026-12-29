# Roles and releases

How roles in Mesa work, and notes for maintainers.

## Roles
Mesa has several roles to help structure our collaboration and recognize great work. They also form a progression path for community members who want to take on increasing responsibility in the project. Since we're all volunteers, everyone contributes what they can when they can - there are no minimum time commitments. Also, the best ideas and contributions can come from anyone, these roles are just a way to coordinate our efforts.

Feel free to reach out to us anytime to discuss your interests and ambitions in the project. We're always happy to chat about how you can grow your involvement in Mesa!

### Contributor
Contributors help improve Mesa through:
- Code contributions
- Documentation improvements
- Bug reports and fixes
- Example models
- Tutorial improvements
- Answering questions
- Participating in discussions
- Testing pre-releases
- Sharing Mesa with others

Everyone can contribute what they can, when they can. No contribution is too small! Contributors who have a PR successfully merged receive the "Contributor" label on GitHub.

### Collaborator
When contributors consistently demonstrate technical skills and community mindset through their contributions, they may be invited to become collaborators. Collaborators help coordinate by:

- Reviewing pull requests
- Triaging issues and discussions
- Coordinating between contributors
- Leading specific areas of development
- Helping new contributors
- Participating in project planning
- Building community

The collaborator role recognizes people who help Mesa grow through both their technical contributions and community involvement. Collaborators receive GitHub triage permissions and the "Collaborator" label.

### Maintainer
Maintainers help guide Mesa's overall development while ensuring the project remains sustainable and welcoming. They focus on:
- Project vision and roadmap
- Major architectural decisions
- Release management
- Community governance
- Mentoring collaborators
- Setting community standards
- Long-term sustainability

Maintainers are selected based on their technical expertise, project understanding, and community leadership. Maintainers receive full repository permissions and the "Member" label.

### Special Roles
In some cases, special roles may be created for specific purposes, such as leading particular initiatives or components within Mesa. These roles are created as needed based on project requirements and may come with specific permissions and labels.

All roles are expected to:
- Follow Mesa's [Code of Conduct](https://github.com/mesa/mesa/blob/main/CODE_OF_CONDUCT.md)
- Communicate respectfully
- Work collaboratively
- Help maintain a welcoming community
- Make decisions transparently

Mesa grows through good ideas and contributions. We're all volunteers working together to make Mesa better. Don't hesitate to reach out to any maintainer to discuss your interests and potential growth within the project!

## Releases
Feature releases (`X.Y.0`) and pre-releases are made from `main`, following the steps below. Patch releases (`X.Y.Z`) are also made from `main` as long as nothing breaking or major has been merged since the last release. Once it has, patch releases are made from a maintenance branch; see [Patch releases](#patch-releases) for what differs.

To create a new release, follow these steps:

1. Ensure all pull requests (PRs) have a clear title and a label for one of the categories in [`.github/release.yml`](https://github.com/mesa/mesa/blob/main/.github/release.yml), which is used to draft the changelog. [This search](https://github.com/mesa/mesa/pulls?q=is%3Apr+is%3Amerged+base%3Amain+-author%3Aapp%2Fdependabot+-author%3Aapp%2Fpre-commit-ci+-label%3Aignore-for-release%2Cbreaking%2Cdeprecation%2Cexperimental%2Cfeature%2Cenhancement%2Cbug%2Cperformance%2Cexample%2Cdocs%2Cci%2Cdependency%2Cdependencies%2Cmaintenance%2Cpackaging+merged%3A%3E%3D2026-12-22) lists the PRs without one, or with only `testing`; change the date at the end to that of the previous release.
2. Navigate to the [Releases](https://github.com/mesa/mesa/releases) section in the GitHub UI and click the _Draft a new release_ button.
3. Specify the upcoming tag in the _Choose a tag_ and _Release title_ fields (e.g., `v3.0.0`).
   - For pre-releases, add a `a`, `b`, or `rc` and a number behind the version tag (see [Versioning](https://packaging.python.org/en/latest/discussions/versioning/)), and check the box _Set as a pre-release_.
4. Use the _Generate release notes_ button to automatically create release notes. Review them carefully for accuracy, and update labels and edit PR titles if necessary (step 1). Labels can be present but wrong: every PR linked from a new [migration guide](https://github.com/mesa/mesa/blob/main/docs/migration_guide.md) entry should be labelled `breaking`. If `main` had patch releases since the previous release, see [Releases after patch releases](#releases-after-patch-releases).
5. Write a _Highlights_ section summarizing the most important features or changes in this release.
6. Copy the release notes and save them by clicking the grey _Save draft_ button. The generated notes link PRs by full URL; in `HISTORY.md`, write them as `#1234`.
7. Open a new PR to update the version number in [`mesa/__init__.py`](https://github.com/mesa/mesa/blob/main/mesa/__init__.py) and add the copied release notes to the [`HISTORY.md`](https://github.com/mesa/mesa/blob/main/HISTORY.md). For stable releases, `docs/_static/switcher.json` is updated automatically when the release tag is pushed.
8. Once this PR is merged, return to the _Releases_ section, set _Target_ to the merge commit of this PR, and publish the draft release. With `main` as target, the release would include any PRs merged later.
9. The [`release.yml`](https://github.com/mesa/mesa/blob/main/.github/workflows/release.yml) CI workflow should automatically create and upload the package to PyPI. Verify this on [PyPI.org](https://pypi.org/project/mesa/).
10. Finally, after release, open a new PR to update the version number in [`mesa/__init__.py`](https://github.com/mesa/mesa/blob/main/mesa/__init__.py) for the next release (e.g., `"3.1.0.dev"`).

A recorded video of this process is [available here](https://youtu.be/JE44jkegmns).

Steps 2–8 can also be done from the terminal, with the [GitHub CLI](https://cli.github.com/) and [`release_notes.py`](https://github.com/mesa/mesa/blob/main/.github/scripts/release_notes.py). Write the _Highlights_ in a file, starting with the `## Highlights` heading, and run this on the branch of the release PR:

```bash
python .github/scripts/release_notes.py vX.Y.Z vPREVIOUS highlights.md
gh release create vX.Y.Z --repo mesa/mesa --draft --target main --title "vX.Y.Z" --notes-file release_notes.md  # add --prerelease for pre-releases
```

The script combines the _Highlights_ with the generated notes, and writes them to `release_notes.md` for the draft release and to `HISTORY.md`. It doesn't update the version in `mesa/__init__.py` (step 7).

When another PR is merged before the release, rebase the branch, run the script again and update the draft. The script replaces the notes it wrote before, so change labels, PR titles or `highlights.md` instead of editing the result:

```bash
gh release edit vX.Y.Z --repo mesa/mesa --notes-file release_notes.md
```

After the release PR is merged, publish the draft for its merge commit:

```bash
gh release edit vX.Y.Z --repo mesa/mesa --target <merge-sha> --draft=false
```

### Releases after patch releases
The generated notes list every PR merged into `main` since the previous release tag on `main`. When patch releases were made from a maintenance branch in the meantime, for example 3.5.1 to 3.5.4 between 4.0.0a0 and 4.0.0a1, many of those PRs were already released there. Leave out:

- PRs listed in the release notes of those patch releases.
- Contributors already listed under _New Contributors_ there.
- A PR and its revert, when both are in the range.

`release_notes.py` leaves out the PRs you pass to `--exclude`, and new contributors whose first PR is one of them.

A backport PR can adapt part of a `main` PR, for example only the bug fix and not the API change. Keep the `main` PR in the notes when the part it adds to this release wasn't backported.

### Patch releases
A patch release is tagged from `main` if `main` contains no breaking or major changes since the last release; then follow the steps above.

Once `main` has moved on to work for the next feature or major release, patch releases backport fixes from `main` to the current stable series. They are then made from the `X.Y.x-maintenance` branch (for example `3.5.x-maintenance`), as described here. Which PRs qualify is decided by the [backport policy](decisions.md#releases-and-documentation).

1. **Pick the PRs.** Start from PRs labelled [`backport-candidate`](https://github.com/mesa/mesa/pulls?q=is%3Apr+is%3Amerged+label%3Abackport-candidate), then go through everything else merged into `main` since the last patch release, for example with `gh pr list --repo mesa/mesa --base main --state merged --search "merged:>=YYYY-MM-DD" --limit 300`. Select the PRs that fit the backport policy. Skip anything that depends on work only on `main`.
2. **Cherry-pick.** Create a branch from the maintenance branch and cherry-pick the selected commits with `git cherry-pick -x`, oldest first, so each commit records where it came from. `main` squash-merges, so a PR is usually one commit. To find the PR for a commit, use `gh api repos/mesa/mesa/commits/<sha>/pulls --jq '.[].number'`.
3. **Adapt where needed.** When the API differs between `main` and the maintenance branch, adapt the change by hand and keep the original author (`git commit --author`). If a PR bundles a fix with a breaking change, backport only the fix, or skip the PR. List every adapted or partly backported PR, and every skipped PR with the reason, in the PR description.
4. **Test.** Run the full test suite as CI does (`pytest tests/ -Werror -Wdefault::PendingDeprecationWarning`) after each group of picks, so a failure points to one PR. Test tooling may have changed since the branch was cut, so a CI fix from `main` sometimes has to be backported first.
5. **Write the release notes.** Draft a release as in steps 2–6 above, with _Target_ set to the maintenance branch. Patch-release notes have so far been written by hand from the list of backported PRs; use the previous patch releases in [`HISTORY.md`](https://github.com/mesa/mesa/blob/main/HISTORY.md) as a template. Add the version bump and the notes as the last commit of the backport branch.
6. **Open one PR into the maintenance branch** with all backports. Don't squash-merge it: that collapses all backports into a single commit. Once it's approved and CI passes, fast-forward the maintenance branch to the PR head instead, which keeps every commit and its SHA:

   ```bash
   git fetch upstream
   git merge-base --is-ancestor upstream/X.Y.x-maintenance <head-sha>   # must succeed
   git push upstream <head-sha>:refs/heads/X.Y.x-maintenance
   ```

   GitHub then marks the PR as merged. If the maintenance branch moved in the meantime, rebase the backport branch first.
7. **Publish the release** pinned to the merged commit rather than the branch name, and mark it as the latest release (a pre-release of the next major version doesn't count as latest):

   ```bash
   gh release edit vX.Y.Z --target <head-sha> --draft=false --latest
   ```

   Check that the `release.yml` workflow uploaded the package to [PyPI](https://pypi.org/project/mesa/).
8. **Prepare the next patch release.** Set the version on the maintenance branch to the next development version (for example `"3.5.3.dev"`).

When you merge a PR on `main` that should go into the next patch release, add the `backport-candidate` label so it's easy to find later.

## Online demo
Read the Docs builds the online demo with each version of the docs, so `stable/demo/` and `latest/demo/` always run the Mesa version they document. The code is in [`docs/demo`](https://github.com/mesa/mesa/tree/main/docs/demo), and the `demo` workflow plays every model in it, weekly and when a PR changes the demo or the visualization. The docs are still published if building the demo fails, so check the Read the Docs log if the demo is missing.

The demo depends on Solara's internals, so its versions are pinned in `docs/demo/requirements.txt`. To update them, change the pins and check that the `demo` workflow passes. If keeping the demo working takes too much work, we can drop it and go back to [py.cafe](https://py.cafe).

To try the demo locally, run in the root of the repository:

```bash
pip install -e ".[rec]" -r docs/demo/requirements.txt
python docs/demo/build.py docs/_build/demo
python -m http.server --directory docs/_build/demo
```
