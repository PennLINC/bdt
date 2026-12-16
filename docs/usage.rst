.. include:: links.rst

.. _usage:

#####
Usage
#####

*BDT* follows the `BIDS Apps`_ command-line convention::

    bdt <bids_dir> <output_dir> participant --datasets NAME=PATH [NAME=PATH ...] --spec SPEC [options]

Only the ``participant`` analysis level exists.


******
Inputs
******

``bids_dir``
    The raw BIDS dataset. It must exist.
    *BDT* does not select data from it;
    it is recorded as the ``raw`` entry of ``DatasetLinks`` in the output
    ``dataset_description.json``.

``--datasets``
    One or more ``NAME=PATH`` pairs.
    Each names a dataset that the spec can select files from:
    derivatives from a preprocessing or post-processing pipeline, or a BIDS-Atlas dataset.
    At least one is required.
    The names are chosen by the user;
    a selection node's ``dataset:`` value must be one of them.
    Each dataset is indexed with PyBIDS_ without BIDS validation.
    The index is cached inside the working directory.

``--spec``
    The pipeline to run: a path to a YAML or JSON spec file (see :doc:`spec`).

``--participant-label``
    The participants to process, with or without the ``sub-`` prefix.
    When omitted, *BDT* processes every subject found in the datasets
    that the spec's participant-level selection nodes read from.


*********
Execution
*********

*BDT* loads and validates the spec before it reads any data.
For each participant it then resolves the selection nodes,
builds one Nipype_ workflow per combination of selected files (see :ref:`spec-fan-out`),
and runs it.

``--nprocs``
    With one process (the default) the workflow runs with Nipype's ``Linear`` plugin;
    with more than one it runs with ``MultiProc``.

``--work-dir``
    Where intermediate files are kept (default: ``./work``).
    Rerunning with the same working directory reuses the results of nodes whose inputs have not
    changed.
    ``--clean-workdir`` empties it first.

``--stop-on-first-crash``
    Stop at the first failed node instead of running the nodes that do not depend on it.

Exit status
===========

*BDT* exits with status 0 on success.
A spec that fails validation, or a selection node that matches no files,
prints a message that names the problem and exits with status 1, before any processing starts.
A failed Nipype node also exits with status 1, and its crash file is written under
``<output_dir>/logs``.
See :doc:`faq` for the common failures.


**********************
Command-line arguments
**********************

.. argparse::
   :ref: bdt.cli.parser._build_parser
   :prog: bdt
   :nodefault:
   :nodefaultconst:


*******
Support
*******

Bug reports and feature requests go to the `issue tracker`_.
