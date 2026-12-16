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
"""Tool-free tests for the ``bdt`` CLI entry point (arg parsing -> run_spec)."""

import pytest

pytest.importorskip('templateflow')  # cli.parser -> config imports templateflow


def test_cli_maps_args_to_run_spec(tmp_path, monkeypatch, capsys):
    """`bdt <bids> <out> participant --datasets … --spec …` calls run_spec correctly."""
    import bdt.engine.pipeline as pipeline
    from bdt.cli.run import main
    from bdt.engine.pipeline import RunResult

    bids = tmp_path / 'bids'
    ds = tmp_path / 'anat'
    out = tmp_path / 'out'
    for d in (bids, ds, out):
        d.mkdir()
    spec = tmp_path / 'spec.yaml'
    spec.write_text('nodes: []\n')

    captured = {}

    def fake_run_spec(
        spec_arg,
        datasets,
        output_dir,
        work_dir,
        subjects=None,
        plugin='Linear',
        plugin_args=None,
        bids_dir=None,
    ):
        captured.update(
            spec=spec_arg,
            datasets=datasets,
            output_dir=str(output_dir),
            work_dir=str(work_dir),
            subjects=subjects,
            plugin=plugin,
            bids_dir=str(bids_dir),
        )
        return [RunResult(subject='125511', selections={}, outputs=[str(output_dir / 'x.tsv')])]

    monkeypatch.setattr(pipeline, 'run_spec', fake_run_spec)

    rc = main(
        [
            str(bids),
            str(out),
            'participant',
            '--datasets',
            f'anat={ds}',
            '--spec',
            str(spec),
            '--participant-label',
            '125511',
            '--work-dir',
            str(tmp_path / 'work'),
        ]
    )

    assert rc == 0
    assert captured['spec'] == str(spec)
    assert captured['datasets'] == {'anat': str(ds)}  # ToDict + stringified
    assert captured['subjects'] == ['125511']
    assert captured['plugin'] == 'Linear'  # nprocs defaults to single-process
    assert captured['bids_dir'] == str(bids)  # positional raw dataset threaded through
    assert 'work' in captured['work_dir']
    printed = capsys.readouterr().out
    assert 'finished' in printed
    assert 'x.tsv' in printed


def test_cli_multiproc_when_nprocs_gt_1(tmp_path, monkeypatch):
    """--nprocs > 1 selects the MultiProc plugin with n_procs."""
    import bdt.engine.pipeline as pipeline
    from bdt.cli.run import main
    from bdt.engine.pipeline import RunResult

    bids = tmp_path / 'bids'
    ds = tmp_path / 'anat'
    for d in (bids, ds):
        d.mkdir()
    spec = tmp_path / 'spec.yaml'
    spec.write_text('nodes: []\n')

    captured = {}

    def fake_run_spec(
        spec_arg,
        datasets,
        output_dir,
        work_dir,
        subjects=None,
        plugin='Linear',
        plugin_args=None,
        bids_dir=None,
    ):
        captured.update(plugin=plugin, plugin_args=plugin_args)
        return [RunResult(subject=None, selections={}, outputs=[])]

    monkeypatch.setattr(pipeline, 'run_spec', fake_run_spec)

    rc = main(
        [
            str(bids),
            str(tmp_path / 'out'),
            'participant',
            '--datasets',
            f'anat={ds}',
            '--spec',
            str(spec),
            '--nprocs',
            '4',
        ]
    )
    assert rc == 0
    assert captured['plugin'] == 'MultiProc'
    assert captured['plugin_args'] == {
        'n_procs': 4,
        'maxtasksperchild': 1,
        'raise_insufficient': False,
    }


def test_cli_rejects_unsupported_analysis_level(tmp_path):
    """Only participant-level is a valid choice; argparse rejects anything else."""
    from bdt.cli.run import main

    bids = tmp_path / 'bids'
    ds = tmp_path / 'anat'
    for d in (bids, ds):
        d.mkdir()
    spec = tmp_path / 'spec.yaml'
    spec.write_text('nodes: []\n')

    with pytest.raises(SystemExit) as exc:  # argparse invalid-choice exit
        main(
            [
                str(bids),
                str(tmp_path / 'out'),
                'group',
                '--datasets',
                f'anat={ds}',
                '--spec',
                str(spec),
            ]
        )
    assert exc.value.code == 2


def test_cli_errors_without_datasets(tmp_path):
    """A run with no --datasets is a clean user error (exit 2)."""
    from bdt.cli.run import main

    bids = tmp_path / 'bids'
    bids.mkdir()
    spec = tmp_path / 'spec.yaml'
    spec.write_text('nodes: []\n')

    rc = main([str(bids), str(tmp_path / 'out'), 'participant', '--spec', str(spec)])
    assert rc == 2


def _cli_inputs(tmp_path):
    """Create the folders and the empty spec a CLI call needs."""
    bids = tmp_path / 'bids'
    ds = tmp_path / 'anat'
    for d in (bids, ds):
        d.mkdir()

    spec = tmp_path / 'spec.yaml'
    spec.write_text('nodes: []\n')
    return bids, ds, spec


def test_cli_passes_memory_limit_to_multiproc(tmp_path, monkeypatch):
    """--mem reaches the MultiProc plugin, in gigabytes."""
    import bdt.engine.pipeline as pipeline
    from bdt.cli.run import main

    bids, ds, spec = _cli_inputs(tmp_path)
    captured = {}

    def fake_run_spec(*args, plugin_args=None, **kwargs):
        captured.update(plugin_args=plugin_args)
        return []

    monkeypatch.setattr(pipeline, 'run_spec', fake_run_spec)

    rc = main(
        [
            str(bids),
            str(tmp_path / 'out'),
            'participant',
            '--datasets',
            f'anat={ds}',
            '--spec',
            str(spec),
            '--nprocs',
            '2',
            '--mem',
            '8G',
            '--work-dir',
            str(tmp_path / 'work'),
        ]
    )
    assert rc == 0
    assert captured['plugin_args']['memory_gb'] == 8


def test_cli_rejects_output_dir_equal_to_an_input(tmp_path, capsys):
    """Writing derivatives into an input dataset is refused before anything runs."""
    from bdt.cli.run import main

    bids, ds, spec = _cli_inputs(tmp_path)

    rc = main(
        [
            str(bids),
            str(ds),
            'participant',
            '--datasets',
            f'anat={ds}',
            '--spec',
            str(spec),
            '--work-dir',
            str(tmp_path / 'work'),
        ]
    )
    assert rc == 2
    assert 'output directory is the same as dataset "anat"' in capsys.readouterr().err


def test_cli_rejects_work_dir_inside_an_input(tmp_path, capsys):
    """A working directory inside an input dataset is refused."""
    from bdt.cli.run import main

    bids, ds, spec = _cli_inputs(tmp_path)

    rc = main(
        [
            str(bids),
            str(tmp_path / 'out'),
            'participant',
            '--datasets',
            f'anat={ds}',
            '--spec',
            str(spec),
            '--work-dir',
            str(bids / 'work'),
        ]
    )
    assert rc == 2
    assert 'inside bids_dir' in capsys.readouterr().err


def test_cli_rejects_duplicate_and_missing_datasets(tmp_path):
    """A repeated dataset name or a missing dataset folder is an argparse error."""
    from bdt.cli.run import main

    bids, ds, spec = _cli_inputs(tmp_path)
    base = [str(bids), str(tmp_path / 'out'), 'participant', '--spec', str(spec), '--datasets']

    with pytest.raises(SystemExit) as exc:
        main([*base, f'anat={ds}', f'anat={bids}'])

    assert exc.value.code == 2

    with pytest.raises(SystemExit) as exc:
        main([*base, f'anat={tmp_path / "missing"}'])

    assert exc.value.code == 2


def test_cli_reports_validation_errors_cleanly(tmp_path, capsys):
    """An invalid spec exits 1 with a message, not a traceback."""
    from bdt.cli.run import main

    bids, ds, _ = _cli_inputs(tmp_path)
    spec = tmp_path / 'bad.yaml'
    spec.write_text('nodes:\n- {name: load, action: select_data, dataset: not_given}\n')

    rc = main(
        [
            str(bids),
            str(tmp_path / 'out'),
            'participant',
            '--datasets',
            f'anat={ds}',
            '--spec',
            str(spec),
            '--work-dir',
            str(tmp_path / 'work'),
        ]
    )
    assert rc == 1
    assert 'SpecValidationError' in capsys.readouterr().err


def test_cli_clean_workdir_and_crash_settings(tmp_path, monkeypatch):
    """--clean-workdir empties BDT's working directory; --stop-on-first-crash reaches Nipype."""
    import bdt.engine.pipeline as pipeline
    from bdt.cli.run import main

    bids, ds, spec = _cli_inputs(tmp_path)
    stale = tmp_path / 'work' / 'bdt_wf' / 'stale.txt'
    stale.parent.mkdir(parents=True)
    stale.write_text('old')

    monkeypatch.setattr(pipeline, 'run_spec', lambda *args, **kwargs: [])

    rc = main(
        [
            str(bids),
            str(tmp_path / 'out'),
            'participant',
            '--datasets',
            f'anat={ds}',
            '--spec',
            str(spec),
            '--work-dir',
            str(tmp_path / 'work'),
            '--clean-workdir',
            '--stop-on-first-crash',
            '-vv',
        ]
    )
    assert rc == 0
    assert not stale.exists()

    from nipype import config as ncfg

    assert ncfg.get('execution', 'stop_on_first_crash') == 'True'
    assert ncfg.get('execution', 'crashdump_dir') == str(tmp_path / 'out' / 'logs')
    assert ncfg.get('logging', 'workflow_level') == 'DEBUG'


def test_help_renders():
    """Every help string survives argparse's %-formatting."""
    from bdt.cli.parser import _build_parser

    assert '--spec' in _build_parser().format_help()


def test_cli_rejects_input_inside_the_scratch_dir(tmp_path, capsys):
    """An input under ``<work_dir>/bdt_wf`` is refused: --clean-workdir would delete it."""
    from bdt.cli.run import main

    bids, _, spec = _cli_inputs(tmp_path)
    work = tmp_path / 'work'
    ds = work / 'bdt_wf' / 'anat'
    ds.mkdir(parents=True)

    rc = main(
        [
            str(bids),
            str(tmp_path / 'out'),
            'participant',
            '--datasets',
            f'anat={ds}',
            '--spec',
            str(spec),
            '--work-dir',
            str(work),
            '--clean-workdir',
        ]
    )
    assert rc == 2
    assert 'inside the scratch directory' in capsys.readouterr().err
    assert ds.is_dir()
