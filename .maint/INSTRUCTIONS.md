# Maintenance instructions for BDT

Run all commands from the **repository root** unless noted otherwise.

---

## One-time project setup

These are settings outside the repository. CI does nothing useful until they are in place.

- **CircleCI**: follow the `PennLINC/bdt` project, and set the `DOCKERHUB_USERNAME` and
  `DOCKERHUB_TOKEN` project environment variables. Without them, the Docker login step is
  skipped silently and the pushes at the end of `image_prep` fail. Dynamic configuration
  ("Enable dynamic config using setup workflows") must be turned on in the project's
  advanced settings.
- **Docker Hub**: the `pennlinc/bdt` and `pennlinc/bdt-base` repositories must exist, and the
  token must be allowed to push to them.
- **Codecov**: nothing to set. The PennLINC organization does not require an upload token,
  so neither `.github/workflows/test.yml` nor the CircleCI `codecov` orb uses one.
- **Read the Docs**: the project builds from `.readthedocs.yaml`.
- **GitHub branch protection**: require the `check-lockfile` check from the "Pixi lock" workflow.

---

## Updating runtime dependencies in Dockerfile.base

`Dockerfile.base` holds the runtime dependencies that are neither Python packages nor conda
packages: the Rust binaries `giftirs` and `trxrs`, MRtrix3's `tckmap`, and a few system libraries.
Connectome Workbench, Python, and the Python packages (including ANTsPy) come from the pixi
environment instead (see the next section).

1. **Edit `Dockerfile.base`** to change the relevant version or tag:
   - **giftirs / trxrs**: update the `--tag` in the matching `cargo install` line.
   - **MRtrix3**: update `TAG_MRTRIX3`, a tag of `pennlinc/qsiprep-mrtrix3`. Only `tckmap`
     and `libmrtrix.so` are copied from that image; add a `COPY` line for any other command.
   - **Ubuntu base**: update the tag (for example, `ARG BASE_IMAGE=ubuntu:jammy-20250730`).
     The Rust build stage and the final stage must use the same base.
   - **System packages**: add or remove `apt-get install` entries.

2. **Bump the date tag** in `Dockerfile` to today's date:

   ```dockerfile
   ARG BASE_IMAGE=pennlinc/bdt-base:<YYYYMMDD>
   ```

   CircleCI fails a pull request that changes `Dockerfile.base` without changing this tag.

3. **Commit and push.** The CircleCI `image_prep` job checks whether the new base
   image tag exists. If not, it builds `Dockerfile.base`, pushes the date tag and
   `latest`, then builds the main image on top of it.

4. **Verify** that the CI image job succeeds and that the new base image appears on Docker Hub
   at `pennlinc/bdt-base:<YYYYMMDD>`.

For local testing:

```bash
docker build -f Dockerfile.base -t pennlinc/bdt-base:<YYYYMMDD> .
docker build --target test -t pennlinc/bdt:test .
python test/run_local_tests.py
docker build --target bdt -t pennlinc/bdt:dev .
```

`scripts/container_smoke_test.sh` checks that every external tool BDT calls is on `PATH`.
The production image runs it during the build, and CircleCI runs it in the test image.
If you add a call to a new external tool, add it to that script.

---

## Updating individual Python dependencies in pyproject.toml

There are two sections that define the dependencies of the environment:

| Section | Managed by | Examples |
|---------|-----------|----------|
| `[project.dependencies]` | PyPI (pip) | nipype, niworkflows, nibabel, nilearn, antspyx |
| `[tool.pixi.dependencies]` | conda (pixi) | python, numpy, scipy, connectome-workbench-cli |

Both are resolved together by pixi when generating `pixi.lock`.
Every entry in `[project.dependencies]` must be a release on PyPI: a `git+https://` reference
cannot be uploaded to PyPI, and it ties every install to an unreleased branch.

1. **Edit the version specifier** in `pyproject.toml`. If you raise a lower bound in
   `[project.dependencies]`, raise the matching `min:` pin in `tox.ini` as well.

2. **Commit and open a pull request.**

3. **The "Pixi lock" GitHub Action (`pixi-lock.yml`) runs automatically** on the PR.
   It runs `pixi lock --check` with a read-only token, then restores the committed `pixi.lock`
   (the check rewrites the workspace package's own version, which changes with every commit,
   even when it passes).

4. **What happens next depends on the PR source:**
   - **Same-repo branch PRs:** if the check failed, the job regenerates `pixi.lock` with
     `datalad run ... -- pixi lock`, uploads the commit as a patch artifact, and fails.
     "Pixi lock push" (`pixi-lock-push.yml`) then validates the patch and pushes a commit that
     changes only `pixi.lock` to the PR branch. Checks on the bot's commit do not start on
     their own: GitHub may hold them as "action required" until a maintainer approves them,
     or not queue them at all. Push another commit, or close and reopen the PR, to run them.
   - **Fork PRs:** the job only checks the lockfile and fails if it is stale. Update
     `pixi.lock` in a Linux environment and push from the contributor branch.
   - **PRs that delete `pixi.lock`** fail with a request to restore it; a deleted lockfile is
     never regenerated.

5. **Review the lockfile update.** `pixi.lock` is marked as binary in `.gitattributes`, so
   GitHub does not render a diff. Inspect it locally with `git diff HEAD~1 -- pixi.lock`.

6. **Merge the PR** once CI passes.

> **Note:** `pixi lock` only runs on Linux (the project specifies `platforms = ["linux-64"]`).
> CI pins pixi v0.58.0; use the same version locally so the lockfile format matches.

`pixi-lock-push.yml` runs on `workflow_run`, which always uses the copy of the file on `main`.
A change to it cannot be tested on a pull request, and takes effect only after it is merged.
Renaming the "Pixi lock" workflow breaks the link between the two.
Third-party actions in both files are pinned to commit SHAs with a `# vX.Y.Z` comment.

---

## Updating all Python dependencies at once with pixi update

`pixi update` resolves every dependency to the latest version compatible with the
specifiers in `pyproject.toml` and rewrites `pixi.lock`. Do this on Linux.

```bash
git checkout -b update-deps
pixi update            # or: pixi update numpy
git add pixi.lock
git commit -m "Update pixi lockfile"
git push -u origin update-deps
```

Open a PR. "Pixi lock" confirms that the lockfile is up to date, and the tests check that
nothing broke.

> **Tip:** `pixi update` can only update within the version ranges declared in
> `pyproject.toml`. To widen a constraint, edit `pyproject.toml` first.

---

## CI workflow trigger conditions

### GitHub Actions

| Workflow | File | Runs on | What it does |
|----------|------|---------|--------------|
| Contribution checks | `lint.yml` | pushes to `main`, PRs | `ruff check`, `ruff format --diff`, codespell |
| Tests | `test.yml` | pushes to `main`, PRs | unit tests through tox on Python 3.12 and 3.13 with the latest releases, and on 3.12 with the minimum versions; no external tools |
| Pixi lock | `pixi-lock.yml` | PRs | checks `pixi.lock` when the PR touches `pyproject.toml` or `pixi.lock` |
| Pixi lock push | `pixi-lock-push.yml` | after a failed "Pixi lock" run | pushes the regenerated lockfile to a same-repo PR branch |
| PR template checks | `pr-template.yml` | PRs | requires the LLM-use boxes of the PR template |

The ruff version is pinned in `lint.yml` and in `.pre-commit-config.yaml`; keep the two in sync.

### CircleCI

`.circleci/config.yml` is only a setup workflow. It runs the `path-filtering` orb and hands
off to `.circleci/continue_config.yml`, which holds the real pipeline.

- A push sets `has_code_changes` when it touches `src/`, `test/`, `scripts/`, `.circleci/`,
  `Dockerfile*`, `.dockerignore`, `pyproject.toml`, `pixi.lock`, `tox.ini` or `Makefile`.
  A docs-only push leaves it false, and the `run_tests` workflow is skipped.
- `run_tests` (branch pushes): `image_prep`, then `unit_tests`, then `merge_coverage`.
- `deploy` (tag pushes): `image_prep` only. The tagged commit already passed on `main`.
- `[skip unit_tests]` in the commit message skips the `unit_tests` job.
  `[skip ci]` skips the whole pipeline.

`image_prep` does the following:

1. Builds the base image if its `BASE_IMAGE` tag is missing from Docker Hub.
2. Builds the `test` image, unless a cache with the same Docker inputs exists.
3. On `main` and on tags only, builds the production image and pushes it to Docker Hub as
   `unstable`, and for a tag also as `latest` and `<tag>`.
4. Pushes the test image to a local registry, which is saved in the build cache for
   `unit_tests`.

The build cache has two keys:

- `build-v1-workflow-<workflow id>-...` is unique per run, so it is always written.
  `unit_tests` restores this one, and therefore always gets the image this run produced.
- `build-v1-deps-...` is keyed on the checksums of `Dockerfile` (which holds the `BASE_IMAGE`
  tag), `pixi.lock`, `scripts/fetch_templates.py` and `scripts/container_smoke_test.sh`.
  A later run with the same inputs restores it and skips the build.
  Jobs after `image_prep` must not read this key: CircleCI caches are immutable, so it can
  point at an older run's image.

If `Dockerfile` starts to copy or run another file, other than the application code that the
tests mount from the checkout, add that file to the deps key.

When no rebuild is needed, `image_prep` pulls the test image from the restored registry.
It never reuses a `pennlinc/bdt:test` image already on the machine: docker layer caching keeps
images from earlier runs of any branch.

`unit_tests` mounts the checkout read-only into the test image and sets
`PYTHONPATH=/tmp/src/bdt/src`, so the tests run against the pushed code and the image only
supplies the environment.

#### `image_prep` rebuild matrix (by file edit)

| Edit | Base image | Test image |
|------|-----------|------------|
| `Dockerfile`, with a new `BASE_IMAGE` tag | rebuilt | rebuilt |
| `Dockerfile`, same `BASE_IMAGE` tag | not rebuilt | rebuilt |
| `Dockerfile.base` only | the job fails: bump the `BASE_IMAGE` tag | |
| `pixi.lock`, `scripts/fetch_templates.py` or `scripts/container_smoke_test.sh` | not rebuilt | rebuilt |
| anything else | not rebuilt | reused from the cache |

---

## Releasing a new version

Versions come from git tags through `hatch-vcs`, with the `nipreps-calver` scheme
(`YY.MINOR.PATCH`, for example `26.0.0`).

### 1. Prepare the release branch

- Ensure `main` is up to date and that all CI checks pass.
- Confirm that the version you plan to release does not already exist as a tag: `git tag -l`.

### 2. Update CITATION.cff

- In `CITATION.cff`, set **`version`** to the new release version and **`date-released`**
  to the release date in `YYYY-MM-DD` format.

### 3. (Optional) Update authorship and Zenodo

- Make sure `.maint/CONTRIBUTORS.md`, `MAINTAINERS.md`, `PIs.md` and `FORMER.md` are up to date,
  then refresh `.zenodo.json` from them and from the git history:

  ```bash
  python .maint/update_authors.py zenodo
  ```

### 4. Base image (if applicable)

- If `Dockerfile.base` changed since the last release, check that the `BASE_IMAGE` date tag in
  `Dockerfile` was bumped with it and that the image is on Docker Hub.

### 5. Commit and push the release preparation

- Commit the release edits with a clear message, for example `Prepare release 26.0.0`,
  through a pull request to `main`.

### 6. Create and push the version tag

```bash
git tag -a 26.0.0 -m "Release 26.0.0"
git push origin 26.0.0
```

Pushing the tag starts the CircleCI `deploy` workflow, which builds the production image and
pushes `pennlinc/bdt:26.0.0`, `latest` and `unstable`.

### 7. Create the GitHub Release

- On GitHub, open **Releases** -> **Draft a new release** and choose the tag.
- Use **"Generate release notes"**, which groups pull requests by label as configured in
  `.github/release.yml`. The documentation links to the GitHub releases page for the changelog.
- Publish the release.

### 8. Post-release (optional)

- **Flagging a release**: if a release turns out to have a severe flaw, add it to
  `.versions.json` on `main` (`{"flagged": {"26.0.0": "reason"}}`). BDT warns users of a
  flagged version at startup.
- **Git blame ignores**: if you added commits to `.git-blame-ignore-revs`, run
  `./.maint/update_ignore_revs.sh` and commit the result.
- **PyPI**: `tox -e build` builds and checks the sdist and wheel; `tox -e publish` uploads them.
  Check first that the `bdt` name on PyPI belongs to this project.

### Release checklist

- [ ] `CITATION.cff` version and date-released set
- [ ] (Optional) Zenodo / authorship updated
- [ ] (If needed) Base image date tag bumped in Dockerfile
- [ ] Changes committed and pushed
- [ ] Version tag created and pushed
- [ ] GitHub Release created and published
