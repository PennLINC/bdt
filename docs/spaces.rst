.. include:: links.rst

.. _spaces:

#####################
Spaces and transforms
#####################

*BDT* does not resample data into a list of output spaces.
Each action works in the space of the data it is given,
and anything else it needs (an atlas, a set of surfaces, a scalar to sample along bundles)
is brought into that space.
This page describes how *BDT* decides which space a file is in,
how it finds the transforms to move between spaces,
and what it does not do.


***************************
Which space is a file in?
***************************

*BDT* reads the space from the file's entities:

1. The ``space-`` entity, when the file has one.
2. Otherwise the ``tpl-`` entity.
   This is how files in a BIDS-Atlas dataset are named
   (``tpl-MNI152NLin2009cAsym_atlas-4S456Parcels_dseg.nii.gz``).
3. Otherwise the native space of the file's datatype:

   .. list-table::
      :header-rows: 1
      :widths: 30 70

      * - Datatype
        - Space assumed
      * - ``func``
        - ``boldref``
      * - ``anat``
        - ``T1w``
      * - ``perf``
        - ``aslref``

   These are the names fMRIPrep_ and ASLPrep_ use in their transform files
   (``from-boldref_to-T1w``, ``from-aslref_to-T1w``), so the transform graph can connect them.
   A ``dwi`` file with no ``space-`` entity is not given a space.

Surfaces without a ``space-`` entity are taken to be in ``T1w`` space.


******************************
When is something resampled?
******************************

For ``parcellate_timeseries`` and ``parcellate_scalar`` on volumetric data:

- If the atlas and the data are in **different named spaces**,
  the atlas is resampled onto the grid of the data file.
  The data are never resampled.
  A discrete atlas (``dseg``) uses nearest-neighbor interpolation;
  a probabilistic atlas (``probseg``) uses linear interpolation.
- If they are in the **same space**, or the space of one of them is unknown,
  no resampling is planned, and the two images must already be on the same voxel grid
  (same shape and affine).
  If they are not, the run stops with an error that names both files and their grids.
  *BDT* does not resample between grids of the same space.

For ``parcellate_scalar_as_tract_profile``, when the scalar and the bundles are in different
spaces, the scalar is resampled (linear interpolation) onto the subject's preprocessed anatomical
image in the bundles' space.

For ``map_scalar_to_surface``, when the scalar and the surfaces are in different spaces,
the surface vertices are moved into the scalar's space.
Only the ``T1w``/``ACPC`` pair is supported.

CIFTI data and CIFTI atlases are not resampled.
A CIFTI atlas must match the data's grayordinates.


*******************
The transform graph
*******************

To resample an image from one space to another, *BDT* builds a graph in which each space is a
node and each transform file is an edge.
The edges come from two sources:

- **Transform files in the input datasets.**
  For the current subject (and session), every ``*_xfm`` file named
  ``from-<X>_to-<Y>`` in any ``--datasets`` dataset is an edge from ``X`` to ``Y``.
  Files with ``mode-points`` are ignored, as are files with ``ACPC`` as either end
  (see :ref:`spaces-acpc`).
- **TemplateFlow.**
  Transforms between standard templates
  (for example ``MNI152NLin2009cAsym`` to ``MNI152NLin6Asym``) are read from the TemplateFlow_
  index, and only the files on the chosen path are downloaded.
  The container image already holds the transforms between ``MNI152NLin2009cAsym`` and
  ``MNI152NLin6Asym``.

*BDT* takes the shortest path between the two spaces.
An affine transform (``.mat`` or ``.txt``) can be used in either direction.
A nonlinear transform (``.h5`` or a displacement field) can be used only in the direction it was
written, so the file for that direction must exist.
The chain is applied in one interpolation step with nitransforms_.

If there is no path, the run stops with ``NoTransformPathError``,
which names the two spaces and lists the spaces the graph knows.


.. _spaces-acpc:

*****************
The ACPC space
*****************

QSIPrep_ and QSIRecon_ write their outputs in ``space-ACPC``,
a rigid realignment of the subject's anatomical image.
The one transform *BDT* computes itself is the rigid transform between ``ACPC`` and ``T1w``:
a brain-masked rigid registration with ANTsPy_ between

- the subject's preprocessed anatomical image with no ``space-`` entity
  (``desc-preproc_T1w``, or ``T2w`` if there is no T1w) and its ``desc-brain`` mask, and
- the subject's ``space-ACPC`` preprocessed anatomical image and its ``desc-brain`` mask.

All four files must be found, exactly once each, in the ``--datasets`` datasets.
In practice this means passing both the anatomical derivatives (fMRIPrep_ or sMRIPrep_)
and the QSIPrep_ derivatives.
Transform files that QSIPrep stores to or from ``ACPC`` are not used.

This registration runs whenever ``ACPC`` is one end of a resampling.


***********************
What *BDT* does not do
***********************

- It does not compute a normalization to a template.
  A path to a standard space exists only if an upstream pipeline wrote the transform.
- It does not resample data to match an atlas; the atlas moves to the data.
- It does not resample between two grids that carry the same space name.
- It does not move surface vertices or streamlines through nonlinear transforms.
  The only vertex transform applied is the rigid ``ACPC``/``T1w`` one.
- It does not check that a transform file is accurate.
