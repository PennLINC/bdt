# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""BDT command-line entry point.

Parses the BIDS-App-style invocation
``bdt <bids_dir> <output_dir> participant --datasets k=path … --spec spec.yaml``
and runs the node-graph pipeline (:func:`bdt.engine.pipeline.run_spec`): load +
statically validate the spec, resolve each selection against the ``--datasets``
roots, compile to a nipype ``Workflow``, and execute it per participant.
"""

from __future__ import annotations

import sys
from pathlib import Path

LOG_LEVELS = ('WARNING', 'INFO', 'DEBUG')


def _check_paths(opts) -> str | None:
    """Return a message if the output or working directory would damage an input dataset."""
    inputs = {'bids_dir': opts.bids_dir, **{f'dataset "{k}"': v for k, v in opts.datasets.items()}}
    # The directory that --clean-workdir clears.
    scratch_dir = (opts.work_dir / 'bdt_wf').resolve()
    for label, path in inputs.items():
        path = Path(path).resolve()
        if opts.output_dir.resolve() == path:
            return (
                f'The output directory is the same as {label} (<{path}>). '
                'Choose a different output directory, so that inputs are not overwritten.'
            )

        if opts.work_dir.resolve().is_relative_to(path):
            return (
                f'The working directory (<{opts.work_dir}>) is inside {label} (<{path}>). '
                'Choose a working directory outside the input datasets.'
            )

        if path.is_relative_to(scratch_dir):
            return (
                f'An input ({label}, <{path}>) is inside the scratch directory '
                f'that BDT manages (<{scratch_dir}>). '
                'Choose a working directory that does not contain the input datasets.'
            )

    return None


def _configure_nipype(log_dir: Path, verbose_count: int, stop_on_first_crash: bool) -> None:
    """Send crash files to ``log_dir`` and set Nipype's verbosity."""
    from nipype import config as ncfg
    from nipype import logging as nlogging

    level = LOG_LEVELS[min(verbose_count, len(LOG_LEVELS) - 1)]
    ncfg.update_config(
        {
            'execution': {
                'crashdump_dir': str(log_dir),
                'crashfile_format': 'txt',
                'stop_on_first_crash': stop_on_first_crash,
            },
            'logging': {
                'workflow_level': level,
                'interface_level': level,
                'utils_level': level,
            },
        }
    )
    nlogging.update_logging(ncfg)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run a BDT spec; return a process exit code."""
    from bdt.cli.parser import _build_parser
    from bdt.engine import pipeline
    from bdt.engine.selection import SelectionError
    from bdt.outputs.sink import OutputCollisionError
    from bdt.spec.model import SpecError
    from bdt.spec.validate import SpecValidationError
    from bdt.transforms.queries import NoTransformPathError

    # The parser restricts ``analysis_level`` to ``participant`` (the only scope the
    # node-graph engine runs today), so an invalid level exits here via argparse.
    opts = _build_parser().parse_args(argv)

    if not opts.datasets:
        print('bdt: at least one --datasets NAME=PATH is required.', file=sys.stderr)
        return 2

    problem = _check_paths(opts)
    if problem:
        print(f'bdt: {problem}', file=sys.stderr)
        return 2

    datasets = {k: str(v) for k, v in opts.datasets.items()}
    work_dir = opts.work_dir / 'bdt_wf'
    if opts.clean_workdir and work_dir.exists():
        from niworkflows.utils.misc import clean_directory

        print(f'bdt: clearing previous BDT working directory: {work_dir}')
        if not clean_directory(work_dir):
            print(f'bdt: could not clear all of the working directory: {work_dir}')

    log_dir = opts.output_dir / 'logs'
    _configure_nipype(log_dir, opts.verbose_count, opts.stop_on_first_crash)

    # A single worker runs the fast, single-process Linear plugin; >1 fans the
    # nipype graph across processes with MultiProc.
    nprocs = opts.nprocs or 1
    plugin = 'MultiProc' if nprocs > 1 else 'Linear'
    plugin_args = None
    if plugin == 'MultiProc':
        plugin_args = {'n_procs': nprocs, 'maxtasksperchild': 1, 'raise_insufficient': False}
        if opts.memory_gb:
            plugin_args['memory_gb'] = opts.memory_gb

    print(f'bdt: running spec {opts.spec!r}')
    print(f'bdt: datasets = {datasets}')
    print(f'bdt: output   = {opts.output_dir}')
    print(f'bdt: subjects = {opts.participant_label or "(auto-discover)"}')
    print(f'bdt: plugin   = {plugin} (n_procs={nprocs})')

    try:
        results = pipeline.run_spec(
            opts.spec,
            datasets,
            opts.output_dir,
            work_dir,
            subjects=opts.participant_label or None,
            plugin=plugin,
            plugin_args=plugin_args,
            bids_dir=opts.bids_dir,
        )
    except (
        SpecError,
        SpecValidationError,
        SelectionError,
        OutputCollisionError,
        NoTransformPathError,
        KeyError,
    ) as exc:
        # spec/validation and resolution errors are user errors -> a clean message
        print(f'bdt: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1

    n_outputs = sum(len(r.outputs) for r in results)
    print(f'bdt: finished — {len(results)} scope(s), {n_outputs} derivative file(s) written.')
    for r in results:
        label = r.subject or 'dataset'
        for path in r.outputs:
            print(f'  [{label}] {path}')

    return 0


if __name__ == '__main__':
    sys.exit(main())
