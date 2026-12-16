.. include:: links.rst

.. _outputs:

#######
Outputs
#######

*BDT* writes a `BIDS Derivatives`_ dataset to ``<output_dir>``.
Only processing nodes with ``write_outputs: true`` write files.
Several of the suffixes and entities below come from BIDS extension proposals that are not yet
part of the specification, and may change.


******
Layout
******

.. code-block:: text

    <output_dir>/
        dataset_description.json
        logs/                                  # only if a node crashed
        sub-<label>/[ses-<label>/]<datatype>/
            sub-<label>_..._<suffix>.<ext>
            sub-<label>_..._<suffix>.json
        tpl-<label>/<datatype>/                # products of nodes under ``dataset:``
            tpl-<label>_..._<suffix>.<ext>

*BDT* does not write an HTML report or a methods boilerplate.

Products of a node in the spec's ``nodes`` list go under the subject (and session) of the data.
Products of a node in the ``dataset`` list go under ``tpl-<space>``,
where the space is the product's ``space`` entity.


**********
File names
**********

A product's name starts from the entities of the node's primary input
(the data being transformed, not the atlas) and is then modified:

- ``atlas-`` is set to the atlas's label when an atlas is wired to the node.
- ``hemi-`` is dropped; no implemented action writes a per-hemisphere product.
- The action may set entities of its own (for example ``stat-``, ``space-fsLR_den-91k``).
- The node's ``desc:`` value, if any, is appended to the source's ``desc-`` in camel case:
  a source with ``desc-preproc`` and a node with ``desc: strict`` give ``desc-preprocStrict``.

Entities are written in this order:

.. code-block:: text

    sub ses task acq ce rec dir run model param hemi space res den atlas seg stat scale label desc

An entity of the source file that is not in this list is not carried into the output name.

If two products of one run resolve to the same path, the run stops before processing
and asks for a ``desc:`` on one of the nodes.

The ``stat-`` entity
====================

Statistic names lose their underscores in file names
(``standard_deviation`` becomes ``stat-standarddeviation``).
When the source file already has a ``stat-`` entity, the two are joined with ``+``:
the per-parcel mean of a ``stat-alff`` map is ``stat-alff+mean``.
TSV column headers keep the readable name.


********
Sidecars
********

Every product has a JSON sidecar with two fields:

.. code-block:: json

    {
      "GeneratedBy": [
        {
          "Name": "bdt",
          "Node": "parcellate_bold",
          "Action": "parcellate_timeseries",
          "Parameters": {"min_coverage": 0.5, "statistics": ["mean"]}
        }
      ],
      "Sources": [
        "bids:fmriprep:sub-01/func/sub-01_task-rest_space-MNI152NLin6Asym_desc-preproc_bold.nii.gz",
        "bids:atlases:tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_atlas-4S456Parcels_dseg.nii.gz"
      ]
    }

``GeneratedBy`` names the spec node, its action, and its parameters as written in the spec.
``Sources`` lists every selected file the product depends on, as BIDS URIs.
The dataset name in each URI is the ``--datasets`` name,
which ``dataset_description.json`` maps to a path.


****************************
``dataset_description.json``
****************************

Written at the start of the run. It contains:

- ``DatasetType``: ``derivative``.
- ``GeneratedBy``: the *BDT* version, followed by the ``GeneratedBy`` entries of every input
  dataset.
- ``DatasetLinks``: each ``--datasets`` name mapped to its absolute path,
  plus ``raw`` mapped to ``bids_dir``.
  A dataset named ``templateflow`` is mapped to the TemplateFlow repository URL.

The paths in ``DatasetLinks`` are the paths the process saw.
When *BDT* runs in a container, these are the mount points inside the container.


*******************
Products by action
*******************

In the names below, ``<source entities>`` stands for the entities inherited from the primary
input, in the order given above.

``parcellate_timeseries``
=========================

Written to the datatype ``func``.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - File
     - Contents
   * - ``..._atlas-<atlas>_stat-<statistic>_timeseries.tsv``
     - One file per statistic. One row per time point, one column per parcel.
   * - ``..._atlas-<atlas>_stat-<statistic>_timeseries.ptseries.nii``
     - CIFTI input with a ``dlabel`` atlas only. One file per statistic.
   * - ``..._atlas-<atlas>_stat-coverage_boldmap.tsv``
     - Volumetric input, or a probabilistic CIFTI atlas. Coverage of each parcel.
   * - ``..._atlas-<atlas>_stat-coverage_boldmap.pscalar.nii``
     - CIFTI input with a ``dlabel`` atlas. Coverage of each parcel.

``parcellate_scalar``
=====================

The suffix and datatype of the source are kept:
a parcellated ``cbf`` map is written to ``perf/`` as ``..._cbf.tsv``,
and a parcellated ``model-tensor_param-fa_dwimap`` to ``dwi/`` as ``..._dwimap.tsv``.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - File
     - Contents
   * - ``..._atlas-<atlas>_<source suffix>.tsv``
     - One row per parcel: a ``node`` column with the parcel name,
       then one column per statistic in the order requested.
       The file keeps the source's own ``stat-`` entity, if it has one.
   * - ``..._atlas-<atlas>_stat-<statistic>_<source suffix>.pscalar.nii``
     - CIFTI input with a ``dlabel`` atlas only. One file per statistic.
   * - ``..._atlas-<atlas>_stat-coverage_map.tsv``
     - Volumetric input, or a probabilistic CIFTI atlas. Coverage of each parcel.
   * - ``..._atlas-<atlas>_stat-coverage_map.pscalar.nii``
     - CIFTI input with a ``dlabel`` atlas. Coverage of each parcel.

``functional_connectivity``
===========================

Written to the datatype ``func``.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - File
     - Contents
   * - ``..._atlas-<atlas>_stat-pearsoncorrelation_relmat.tsv``
     - Parcel-by-parcel correlation matrix.
   * - ``..._atlas-<atlas>_stat-pearsoncorrelation_boldmap.pconn.nii``
     - CIFTI ``ptseries`` input only.

``map_scalar_to_surface``
=========================

This action produces a left and a right metric on the subject's native mesh.
It is an intermediate for ``resample_surface_scalar``;
do not set ``write_outputs`` on it.

``resample_surface_scalar``
===========================

The suffix and datatype of the source are kept.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - File
     - Contents
   * - ``..._space-fsLR_den-91k_<source suffix>.dscalar.nii``
     - Both hemispheres on the fsLR mesh, medial wall removed. No TSV is written.

``tractogram_to_pseg``
======================

Written to the datatype ``dwi``.
The ``bundle-`` entity of the sources is dropped and ``atlas-`` is set from the ``atlas``
parameter.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - File
     - Contents
   * - ``..._atlas-<atlas>_probseg.nii.gz``
     - Without ``threshold``: 4D image, one volume per bundle, values in the range 0 to 1.
   * - ``..._atlas-<atlas>_dseg.nii.gz``
     - With ``threshold``: 4D image, one binary volume per bundle.
   * - ``..._atlas-<atlas>_probseg.tsv`` or ``..._dseg.tsv``
     - Labels: ``index`` and ``name`` columns, one row per volume.

``parcellate_scalar_as_tract_profile``
======================================

Written to the datatype ``dwi``, with the entities of the scalar.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - File
     - Contents
   * - ``..._tractprofile.tsv``
     - One row per bundle and node: ``bundle``, ``node`` (starting at 1), ``mean``, ``std``.


*****************
Working directory
*****************

Intermediate files, the PyBIDS indices of the input datasets,
and Nipype's per-node results are kept under ``--work-dir``.
The directory can be deleted once a run has finished.
