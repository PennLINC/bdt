# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2024 The NiPreps Developers <nipreps@gmail.com>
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
"""Parser."""

import sys

from bdt import __version__


def _build_parser(**kwargs):
    """Build parser object.

    ``kwargs`` are passed to ``argparse.ArgumentParser`` (mainly useful for debugging).
    """

    from argparse import Action, ArgumentDefaultsHelpFormatter, ArgumentParser
    from functools import partial
    from pathlib import Path

    from packaging.version import InvalidVersion, Version

    from bdt.cli.version import check_latest, is_flagged

    class ToDict(Action):
        def __call__(self, parser, namespace, values, option_string=None):
            d = {}
            for spec in values:
                try:
                    name, loc = spec.split('=')
                    loc = Path(loc)
                except ValueError:
                    loc = Path(spec)
                    name = loc.name

                if name in d:
                    parser.error(f'Received duplicate dataset name in {option_string}: {name}')

                if not loc.is_dir():
                    parser.error(f'Dataset "{name}" is not a directory: <{loc}>.')

                d[name] = loc.absolute()

            setattr(namespace, self.dest, d)

    def _path_exists(path, parser):
        """Ensure a given path exists."""
        if path is None or not Path(path).exists():
            raise parser.error(f'Path does not exist: <{path}>.')

        return Path(path).absolute()

    def _min_one(value, parser):
        """Ensure an argument is not lower than 1."""
        value = int(value)
        if value < 1:
            raise parser.error("Argument can't be less than one.")

        return value

    def _to_gb(value):
        scale = {'G': 1, 'T': 10**3, 'M': 1e-3, 'K': 1e-6, 'B': 1e-9}
        digits = ''.join([c for c in value if c.isdigit()])
        units = value[len(digits) :] or 'M'
        return int(digits) * scale[units[0]]

    def _drop_sub(value):
        return value.removeprefix('sub-')

    verstr = f'BDT v{__version__}'

    parser = ArgumentParser(
        description=f'BDT: BIDS Derivatives Transformer v{__version__}',
        epilog='See https://bids-derivative-transformer.readthedocs.io',
        formatter_class=ArgumentDefaultsHelpFormatter,
        **kwargs,
    )
    PathExists = partial(_path_exists, parser=parser)
    PositiveInt = partial(_min_one, parser=parser)

    # Arguments as specified by BIDS-Apps
    # required, positional arguments
    # IMPORTANT: they must go directly with the parser object
    parser.add_argument(
        'bids_dir',
        action='store',
        type=PathExists,
        help=(
            'The root folder of the raw BIDS dataset the derivatives were made from. '
            'BDT does not read data from it; '
            'it is recorded as the "raw" dataset in the output dataset_description.json.'
        ),
    )
    parser.add_argument(
        'output_dir',
        action='store',
        type=lambda path: Path(path).absolute(),
        help='The output path for the derivatives BDT writes.',
    )
    parser.add_argument(
        'analysis_level',
        choices=['participant'],
        help=(
            "Processing stage to be run, only 'participant' in the case of "
            'BDT (see BIDS-Apps specification).'
        ),
    )

    g_bids = parser.add_argument_group('Options for selecting inputs')
    g_bids.add_argument(
        '--participant-label',
        '--participant_label',
        action='store',
        nargs='+',
        type=_drop_sub,
        help=(
            'A space delimited list of participant identifiers or a single '
            'identifier (the sub- prefix can be removed). '
            'If not set, participants are found in the datasets the spec selects from.'
        ),
    )
    g_bids.add_argument(
        '-d',
        '--datasets',
        action=ToDict,
        metavar='NAME=PATH',
        nargs='+',
        help=(
            'The derivative and atlas datasets to read from. '
            'These must be provided as named folders '
            '(e.g., `--datasets smriprep=/path/to/smriprep atlases=/path/to/atlases`); '
            'the names are what selection nodes reference in the spec.'
        ),
    )
    g_bids.add_argument(
        '--spec',
        required=True,
        action='store',
        metavar='SPEC',
        help=(
            'The BDT node-graph spec: a path to a YAML or JSON file. '
            'Defines the selection and processing nodes to run.'
        ),
    )

    g_perfm = parser.add_argument_group('Options to handle performance')
    g_perfm.add_argument(
        '--nprocs',
        '--nthreads',
        '--n_cpus',
        '--n-cpus',
        dest='nprocs',
        action='store',
        type=PositiveInt,
        help=(
            'Maximum number of processes to run at once. '
            'With more than one, independent nodes run in parallel.'
        ),
    )
    g_perfm.add_argument(
        '--mem',
        '--mem_mb',
        '--mem-mb',
        dest='memory_gb',
        action='store',
        type=_to_gb,
        metavar='MEMORY_MB',
        help=(
            'Upper bound memory limit for BDT processes, in megabytes unless a unit is given '
            '(e.g., 16G). Only used when running more than one process.'
        ),
    )

    g_other = parser.add_argument_group('Other options')
    g_other.add_argument('--version', action='version', version=verstr)
    g_other.add_argument(
        '-v',
        '--verbose',
        dest='verbose_count',
        action='count',
        default=0,
        help=(
            'Increases log verbosity for each occurrence: -v shows node progress, -vv debug output'
        ),
    )
    g_other.add_argument(
        '-w',
        '--work-dir',
        action='store',
        type=lambda path: Path(path).absolute(),
        default=Path('work').absolute(),
        help='Path where intermediate results should be stored',
    )
    g_other.add_argument(
        '--clean-workdir',
        action='store_true',
        default=False,
        help=(
            'Clears working directory of contents before running. '
            'Use of this flag is not recommended when running concurrent processes of BDT.'
        ),
    )
    g_other.add_argument(
        '--stop-on-first-crash',
        action='store_true',
        default=False,
        help='Stop as soon as one node fails, instead of running the nodes that can still run.',
    )

    try:
        currentv = Version(__version__)
    except InvalidVersion:
        # A source tree without version metadata ("0+unknown"); nothing to compare
        return parser

    latest = check_latest()
    if latest is not None and currentv < latest:
        print(
            f"""\
You are using BDT v{currentv}, and a newer version of BDT is available: v{latest}.
Please check out our documentation about how and when to upgrade:
https://bids-derivative-transformer.readthedocs.io""",
            file=sys.stderr,
        )

    _blist = is_flagged()
    if _blist[0]:
        _reason = _blist[1] or 'unknown'
        print(
            f"""\
WARNING: Version {__version__} of BDT (current) has been FLAGGED
(reason: {_reason}).
That means some severe flaw was found in it and we strongly
discourage its usage.""",
            file=sys.stderr,
        )

    return parser
