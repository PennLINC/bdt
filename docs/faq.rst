.. include:: links.rst

.. _faq:

#######################
FAQ and troubleshooting
#######################

.. contents::
    :local:
    :depth: 1


**********************************************************************
Which pipelines' outputs can I use?
**********************************************************************

Any dataset that PyBIDS_ can index and whose files carry the entities the spec filters on.
*BDT* is developed against the outputs of fMRIPrep_, sMRIPrep_, ASLPrep_, XCP-D_, QSIPrep_, and
QSIRecon_, and against atlases from AtlasPack.
Input datasets are not validated.


**********************************************************************
``SelectionError``: a selection node matched no files
**********************************************************************

The message names the node, its dataset, its filters, and the subject.
Common causes:

- A filter uses a file-name key instead of the PyBIDS entity name
  (``acq`` instead of ``acquisition``, ``stat`` instead of ``statistic``,
  ``tpl`` instead of ``template``).
- The ``extension`` filter is missing its leading dot or its compression suffix
  (``.nii.gz``, not ``nii``).
- The subject does not have the file. A selection node must match for every subject that is run;
  restrict the run with ``--participant-label``.
- ``desc: Query.NONE`` is needed, or was used where the file does have a ``desc-`` entity.


**********************************************************************
The run produced too many outputs
**********************************************************************

A selection node that matches several files makes *BDT* run the pipeline once per file,
and several such nodes multiply (see :ref:`spec-fan-out`).
Add filters (``task``, ``run``, ``desc``, ``res``, ``den``) until each node matches what you mean.


**********************************************************************
``ValueError``: the atlas and the data are on different voxel grids
**********************************************************************

The atlas and the data carry the same space name (or one has no known space),
so no resampling was planned, but the two images do not share a shape and affine.
*BDT* resamples an atlas only between different named spaces (see :doc:`spaces`).
Select the atlas at the resolution of the data (for example with a ``res`` filter),
or select data and atlas in different spaces that a transform connects.


**********************************************************************
``NoTransformPathError``: no transform chain
**********************************************************************

The atlas (or scalar) and the data are in different spaces and no chain of transform files
connects them.
The message lists the spaces *BDT* found.
Check that:

- the dataset holding the subject's ``from-<X>_to-<Y>_xfm`` files is passed with ``--datasets``
  (for fMRIPrep_ these are in the ``anat`` and ``func`` folders of the same derivatives);
- for a pair of standard templates, TemplateFlow_ provides a transform between them,
  and the machine can reach TemplateFlow or has the file cached;
- the path does not depend on using a nonlinear transform backwards.
  Only affine transforms are inverted.


**********************************************************************
``ValueError``: could not resolve a brain mask
**********************************************************************

Volumetric parcellation needs the ``desc-brain`` mask that matches the data file.
*BDT* looks in all ``--datasets`` datasets for a ``mask`` with the same space, session, and
acquisition entities.
The message shows the queries it tried and what each matched.
Pass the dataset that holds the mask, or check that the mask exists in the data's space.


**********************************************************************
An ``ACPC`` step fails to find an anatomical image or mask
**********************************************************************

Resampling to or from ``space-ACPC`` requires a registration that needs four files
(see :ref:`spaces-acpc`).
Pass both the anatomical derivatives and the QSIPrep_ derivatives with ``--datasets``.


**********************************************************************
``Atlas ... has no labels sidecar``
**********************************************************************

Each atlas image needs a TSV with ``index`` and ``name`` columns in the same directory,
named like the image (optionally without ``den-`` or ``res-``).


**********************************************************************
``tckmap`` is not found
**********************************************************************

``tractogram_to_pseg`` calls MRtrix3_'s ``tckmap``.
MRtrix3 is not in the container image, so this action fails there.
Run *BDT* from a Python environment that has MRtrix3 on the ``PATH``
(see :doc:`installation`).


**********************************************************************
``NotImplementedError`` for an action
**********************************************************************

The action is registered but has no implementation yet (see :ref:`spec-planned`).


**********************************************************************
Where are the logs and crash files?
**********************************************************************

Progress is printed to the terminal.
When a node fails, Nipype_ writes a plain-text crash file under ``<output_dir>/logs``,
with the node's inputs and the traceback.
The node's working directory, with its inputs and command line, is under ``--work-dir``.


**********************************************************************
Rerunning after a fix
**********************************************************************

Rerun the same command with the same ``--work-dir``.
Nodes whose inputs have not changed are not run again.
Use ``--clean-workdir`` to start from nothing.
