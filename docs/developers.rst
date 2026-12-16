.. include:: links.rst

.. _developers:

##########
Developers
##########

Contributions are welcome, but please read ``CONTRIBUTING.md`` in the `GitHub repository`_ first:
open or comment on an issue before opening a pull request.


*****************
Repository layout
*****************

The package uses a ``src`` layout.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Path
     - Contents
   * - ``src/bdt/cli/``
     - The command-line parser (``parser.py``) and entry point (``run.py``).
   * - ``src/bdt/spec/``
     - The spec: the action registry (``actions.py``), parsing (``model.py``, ``load.py``),
       and validation (``validate.py``).
   * - ``src/bdt/engine/``
     - File selection (``selection.py``, ``pybids_provider.py``),
       the workflow factory for each action (``factories.py``),
       the compiler from a spec to a Nipype workflow (``workflow.py``),
       and the driver (``pipeline.py``).
   * - ``src/bdt/outputs/``
     - Output planning (``plan.py``), file naming and writing (``sink.py``),
       sidecars (``provenance.py``), and ``dataset_description.json``.
   * - ``src/bdt/transforms/``
     - The transform graph and the queries over it.
   * - ``src/bdt/interfaces/``
     - Nipype interfaces.
   * - ``src/bdt/utils/``
     - Helper functions.
   * - ``src/bdt/data/``
     - Package data, including the PyBIDS entity configuration (``bdt_entities.json``).
   * - ``test/``
     - The test suite.
   * - ``scripts/``
     - Example specs and the commands that run them.
   * - ``docs/``
     - This documentation. ``docs/dev`` and ``docs/superpowers`` hold design notes that are not
       part of the built documentation.


***********************
Development environment
***********************

*BDT* requires Python 3.12 or newer.

.. code-block:: bash

    git clone https://github.com/PennLINC/bdt.git
    cd bdt
    pip install -e ".[tests,doc]"

The locked environment used for the container image is defined with pixi in ``pyproject.toml``
and ``pixi.lock``.
The lock file can be regenerated only on Linux.


*****
Tests
*****

Tests live in ``test/``, outside the package, and run with ``pytest``:

.. code-block:: bash

    pytest test

Tests marked ``integration`` are skipped by default.
Most tests build specs, output plans, and workflows without running external tools,
so they do not need Connectome Workbench or imaging data.


*************
Documentation
*************

.. code-block:: bash

    python -m sphinx -b html docs docs/_build/html

The build imports *BDT* to render the command-line table and the API reference,
so *BDT* must be installed in the environment.


****************
Adding an action
****************

An action is defined in three places, plus its tests.

1. **Register it** in ``src/bdt/spec/actions.py``.
   Add an ``ActionSpec`` to ``_ACTIONS`` with:

   - its input roles, and for each role the data formats it accepts and whether it is
     grouped (``fan_out=False``);
   - the format it produces;
   - the parameter names it accepts (the validator rejects any other);
   - an ``OutputSpec`` giving the suffix, extension, and datatype of its product,
     the role whose entities seed the file name (``primary_role``),
     and any fixed entities.

   Registration alone makes the action pass validation.
   Until it has a factory, running it raises ``NotImplementedError``.

2. **Add a factory** in ``src/bdt/engine/factories.py``.
   Write an ``init_<action>_wf(node, name=None, context=None)`` function decorated with
   ``@workflow_factory('<action>')`` that returns a Nipype workflow with

   - an ``inputnode`` with one field per role, and
   - an ``outputnode`` whose ``out`` field holds the primary product.
     Secondary products go on other fields.

   ``node.parameters`` holds the parameters from the spec.
   ``context`` (a ``FactoryContext``) resolves anything not wired by role:
   the space and entities of an input, transform files, and auxiliary files such as masks.

3. **Plan the outputs** in ``src/bdt/outputs/plan.py``.
   ``build_sink_plan`` turns the action's ``OutputSpec`` into the list of files to write.
   A new action needs changes there only if the ``OutputSpec`` fields cannot express its
   products.
   Each planned product names the ``outputnode`` field it reads.

4. **Add tests** in ``test/``: validation of good and bad wiring (``test/spec``),
   the planned file names, and construction of the workflow (``test/engine``).

Then document the action in ``docs/spec.rst`` and ``docs/outputs.rst``.
