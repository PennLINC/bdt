# AGENTS.md -- BDT

This file provides instructions for AI coding agents and human maintainers working on **BDT** (the BIDS Derivative Transformer), a BIDS App that applies post-hoc transformations to BIDS derivatives.

---

## How BDT Relates to the Other PennLINC BIDS Apps

BDT shares its packaging, container, CI, and release conventions with **qsiprep**, **qsirecon**, **xcp_d**, and **aslprep**. Its code is organized differently, so read this section before applying habits from those repositories.

| | qsiprep / qsirecon / xcp_d / aslprep | BDT |
|---|---|---|
| Layout | flat (`<pkg>/`) | `src/bdt/`, tests in top-level `test/` |
| What runs | a fixed pipeline with command-line options | whatever the user's YAML spec describes |
| Workflow code | `workflows/*.py`, `init_<name>_wf` factories | `engine/factories.py`, one factory per action |
| Run-time settings | `config` singleton, serialized to ToML | arguments passed from `cli/run.py` to `engine.pipeline.run_spec` |
| Output writing | `DerivativesDataSink` | `outputs/plan.py` (names) and `outputs/sink.py` (writing) |
| Reports | HTML report and methods boilerplate | none |
| Integration tests | pytest markers, test datasets in CircleCI | none yet; unit tests only |

### Shared Conventions That Do Apply

- **Ecosystem**: [NiPreps](https://www.nipreps.org/) stack: **nipype** (workflow engine), **niworkflows**, **pybids**, **nibabel**, **nilearn**, **templateflow**. Contributions follow the [NiPreps contributing guidelines](https://www.nipreps.org/community/CONTRIBUTING/).
- **Interfaces** (`src/bdt/interfaces/`): standard Nipype patterns. Define `_InputSpec` / `_OutputSpec` with `BaseInterfaceInputSpec` / `TraitedSpec`, give every trait a `desc=`, implement `_run_interface(self, runtime)` (never `run()`), return `runtime`, and set outputs through `self._results['field'] = value`.
- **Code style**: `ruff format` and `ruff check` with the extended rule set (F, E, W, I, UP, YTT, S, BLE, B, A, C4, DTZ, T10, EXE, FA, ISC, ICN, PT, Q). Single quotes, line length 99. Only `S105`, `S311` and `S603` are ignored. The ruff version is pinned in `.github/workflows/lint.yml` and `.pre-commit-config.yaml`; keep the two in sync.
- **BIDS**: outputs follow the BIDS Derivatives specification. Query input datasets with `pybids.BIDSLayout` (wrapped by `engine/pybids_provider.py`).
- **Versions**: derived from git tags by `hatch-vcs` with the `nipreps-calver` scheme. `src/bdt/_version.py` is generated; import `__version__` from `bdt`.
- **Releases**: GitHub release notes are generated from pull-request labels (`.github/release.yml`). `.maint/INSTRUCTIONS.md` has the release steps.
- **Docs**: Sphinx with `sphinx_rtd_theme`, sources in `docs/`, built by Read the Docs from `.readthedocs.yaml`.

---

## Repository Details

| Item | Value |
|------|-------|
| Package name | `bdt` |
| Default branch | `main` |
| Entry point | `bdt.cli.run:main` |
| Python requirement | `>=3.12` |
| Build backend | hatchling + hatch-vcs + nipreps-versions |
| Linter | ruff 0.15.0 |
| Pre-commit | Yes (ruff v0.15.0) |
| Tox | Yes |
| Docker base | `pennlinc/bdt-base:<YYYYMMDD>` |
| Dockerfile | Pixi-based multi-stage (`build`, `templates`, `test`, `bdt`) |

## Architecture

```
CLI (cli/parser.py, cli/run.py)
  -> spec (spec/load.py, validate.py, actions.py, model.py)
    -> selection of input files (engine/selection.py, pybids_provider.py)
      -> one Nipype workflow per processing unit (engine/workflow.py, factories.py)
        -> planned output names (outputs/plan.py), written by outputs/sink.py
```

- **Spec** (`src/bdt/spec/`): `load.py` parses the YAML (`dataset:` and `nodes:` sections) into the dataclasses in `model.py`; `validate.py` checks it; `actions.py` is the registry of actions, with each action's input roles, parameters and outputs.
- **Engine** (`src/bdt/engine/`): `pipeline.run_spec` is the single entry point used by the CLI. It selects files, plans outputs, checks for collisions between output names, builds the workflows, and runs them. `factories.py` maps each action to the Nipype nodes that implement it.
- **Transforms** (`src/bdt/transforms/`): a graph of spaces. Edges come from transform files found in the input datasets and from TemplateFlow; the engine finds the path between a file's space and the requested one.
- **Outputs** (`src/bdt/outputs/`): `plan.py` builds BIDS names, `sink.py` writes files and sidecars, `provenance.py` records sources, `dataset_description.py` writes the description with the `DatasetLinks`.
- **Interfaces** (`src/bdt/interfaces/`): Workbench, CIFTI, parcellation, tractography, and transform interfaces.

### Adding an Action

1. Register it in `spec/actions.py` (roles, parameters, outputs).
2. Add its factory to `engine/factories.py`.
3. Add or reuse interfaces in `interfaces/`.
4. Document it in `docs/spec.rst`.
5. Add tests under `test/engine/` (routing and interface behavior) and `test/spec/` (validation).
6. If it calls a new external tool, add the tool to the image and to `scripts/container_smoke_test.sh`.

### Unused Template Code

BDT started from the NiPreps application template. These modules are left from it and are **not** used by the engine: `config.py`, `reports/`, `interfaces/reportlets.py`, `interfaces/bids.py`, `utils/bids.py`, and `data/io_spec.json`, `data/reports-spec.yml`, `data/atlas_bids_config.json`, `data/bdt_entities.json`, `data/boilerplate.bib`. Do not build new features on them without first deciding whether BDT should adopt the config singleton and reports; otherwise they are candidates for removal.

### Coverage Thresholds

Every parcellation interface keeps a parcel when `coverage >= min_coverage - COVERAGE_TOLERANCE` (`utils/statistics.py`). The tolerance absorbs floating-point error for a parcel that is exactly at the threshold, and the CIFTI and NIfTI paths must agree. Keep this comparison when adding a parcellation path.

## External Tools

| Tool | Source | Used for |
|------|--------|----------|
| Connectome Workbench (`wb_command`) | conda-forge, through pixi | surface and CIFTI operations |
| ANTs | `antspyx` from PyPI | volumetric transforms |
| `giftirs` | built from source in `Dockerfile.base` | GIFTI operations |
| `trxrs` | built from source in `Dockerfile.base` | tractogram operations |
| MRtrix3 `tckmap` | copied from `pennlinc/qsiprep-mrtrix3` in `Dockerfile.base` | `tractogram_to_pseg` |

Only `tckmap` and `libmrtrix.so` are copied from the MRtrix3 build image. An action that needs another MRtrix3 command must add that command to `Dockerfile.base`.

## Testing

- Tests live in `test/` and run without neuroimaging data, network access, or external tools. Interfaces that need `wb_command` and similar tools are tested through their command lines or with stand-ins.
- `test/conftest.py` has two autouse fixtures: one changes into `tmp_path`, because interfaces write to the working directory (tests once left files in the repository root and raced under `pytest-xdist`); one stubs the release check in `bdt.cli.version`, so that no test reaches the network.
- Refer to repository files by a path built from `__file__`, not by a path relative to the working directory.
- Run with `tox` (as GitHub Actions does) or `pytest test -n auto`. `python test/run_local_tests.py` runs the suite inside the `pennlinc/bdt:test` image with the checkout mounted.

## Docker

- `Dockerfile.base` holds only what pixi cannot provide: the Rust binaries `giftirs` and `trxrs`, MRtrix3's `tckmap`, and system libraries. The base image is named `pennlinc/bdt-base:<YYYYMMDD>` and is pinned by `ARG BASE_IMAGE` on the first line of `Dockerfile`.
- The base image is rebuilt only when its tag is absent from Docker Hub. CircleCI fails a pull request that changes `Dockerfile.base` without changing `BASE_IMAGE`.
- `Dockerfile` builds the pixi environments from `pixi.lock`, fetches TemplateFlow templates with `scripts/fetch_templates.py`, and has `test` and `bdt` targets. The `test` target carries `org.opencontainers.image.revision`, which CI uses to refuse running tests against a stale image.
- `scripts/container_smoke_test.sh` checks every external tool; the production image runs it during the build.

## CircleCI

- `.circleci/config.yml` is a `setup: true` workflow that runs the `path-filtering` orb and hands off to `.circleci/continue_config.yml`. A docs-only push skips the pipeline.
- `continue_config.yml` defines `run_tests` (branch pushes: `image_prep`, `unit_tests`, `merge_coverage`) and `deploy` (tag pushes: `image_prep` only).
- The build cache uses two keys: a workflow-scoped key that `unit_tests` reads, and a shared `-deps-` key on the checksums of `Dockerfile`, `pixi.lock`, `scripts/fetch_templates.py` and `scripts/container_smoke_test.sh`, which lets a later run skip the build. Jobs after `image_prep` must not read the deps key. Add any new file that `Dockerfile` copies or runs to the deps key.
- `image_prep` never reuses a `pennlinc/bdt:test` image already on the machine; it pulls from the registry restored with the cache (see PennLINC/qsirecon#442).
- Docker Hub credentials are `$DOCKERHUB_USERNAME` / `$DOCKERHUB_TOKEN`, as in aslprep and xcp_d.

## GitHub Workflows

- `lint.yml`: ruff and codespell. `test.yml`: tox on Python 3.12 and 3.13, plus a minimum-versions run. `pr-template.yml`: pull-request template checks.
- `pixi-lock.yml` ("Pixi lock") and `pixi-lock-push.yml` ("Pixi lock push") keep `pixi.lock` in sync with `pyproject.toml`, split so that a pull request's code never runs in a job that can write to the repository (as in PennLINC/xcp_d#1674). `.maint/INSTRUCTIONS.md` describes them step by step.
  - "Pixi lock" runs on `pull_request` with a read-only token. It runs `pixi lock --check`, then restores the committed file with `git checkout -- pixi.lock`, because the check rewrites the workspace package's version even when it passes. Do not move the check under `datalad run`.
  - "Pixi lock push" runs on `workflow_run`, treats the patch artifact as untrusted, and pushes only a change to `pixi.lock`. Keep its checks if you edit it. It uses the copy of the file on `main`, so a change to it cannot be tested on a pull request.
  - Third-party actions are pinned to commit SHAs with a `# vX.Y.Z` comment.
  - Require `check-lockfile` as the status check.

## Dependencies

- Every entry in `[project.dependencies]` must be a release on PyPI. Do not add `git+https://` references.
- Conda packages (`[tool.pixi.dependencies]`) come from conda-forge only.
- When raising a lower bound in `pyproject.toml`, raise the matching `min:` pin in `tox.ini`.
- `pixi lock` runs on Linux only (`platforms = ["linux-64"]`), with pixi v0.58.0.
