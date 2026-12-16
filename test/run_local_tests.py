#!/usr/bin/env python3
"""Run BDT's tests in the test Docker image, the way CircleCI does.

Build the image first::

    docker build --target test -t pennlinc/bdt:test .

Then, from anywhere in the repository::

    python test/run_local_tests.py
    python test/run_local_tests.py -k parcellate

The checkout is mounted read-only, and ``PYTHONPATH`` points the tests at its ``src`` folder,
so the image only needs rebuilding when the dependencies change.
This script uses only the standard library, so that BDT does not need to be installed to run it.
"""

import argparse
import subprocess
import sys
from pathlib import Path

MOUNT = '/tmp/src/bdt'  # noqa: S108 - a path inside the container


def _get_parser():
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '-k',
        dest='test_regex',
        metavar='PATTERN',
        default=None,
        help='Only run tests that match this expression.',
    )
    parser.add_argument(
        '-m',
        dest='test_mark',
        metavar='LABEL',
        default=None,
        help='Only run tests with this mark.',
    )
    parser.add_argument(
        '--image',
        default='pennlinc/bdt:test',
        help='Docker image to run the tests in.',
    )
    return parser


def build_command(test_regex=None, test_mark=None, image='pennlinc/bdt:test'):
    """Build the ``docker run`` command, as a list of arguments."""
    repo = Path(__file__).resolve().parents[1]
    command = [
        'docker',
        'run',
        '--rm',
        '-e',
        f'PYTHONPATH={MOUNT}/src',
        '-v',
        f'{repo}:{MOUNT}:ro',
        '-w',
        MOUNT,
        '--entrypoint',
        'pytest',
        image,
        '-p',
        'no:cacheprovider',
    ]
    if test_regex:
        command += ['-k', test_regex]

    if test_mark:
        command += ['-rP', '-o', 'log_cli=true', '-m', test_mark]

    command.append('test')
    return command


def _main(argv=None):
    """Run the tests and return pytest's exit code."""
    options = _get_parser().parse_args(argv)
    command = build_command(**vars(options))
    print(' '.join(command))
    return subprocess.run(command, check=False).returncode  # noqa: S603


if __name__ == '__main__':
    sys.exit(_main())
