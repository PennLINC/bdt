.. include:: links.rst

.. _spec:

#############
The spec file
#############

A *BDT* run is defined by a **spec**: a YAML (or JSON) file, passed with ``--spec``,
that describes a graph of nodes.
**Selection nodes** pick files out of the datasets named with ``--datasets``.
**Processing nodes** take the outputs of other nodes and transform them.
A processing node writes derivatives only if it sets ``write_outputs: true``;
otherwise its result is an intermediate that other nodes can use.


*********
Structure
*********

A spec is a mapping with up to two keys, each holding a list of nodes.
No other top-level key is allowed, and at least one node is required.

``dataset``
    Nodes that do not depend on the participant.
    Their selections are resolved without a subject filter.
    This is where atlases from a BIDS-Atlas dataset are selected.
    A node in this list may not take input from a node in ``nodes``.

``nodes``
    Nodes that run once per participant.
    They may take input from nodes in either list.

.. code-block:: yaml

    dataset:
    - name: atlas
      action: select_atlases
      dataset: atlases
      filters: {atlas: 4S456Parcels, template: MNI152NLin2009cAsym, extension: .nii.gz}

    nodes:
    - name: bold
      action: select_data
      dataset: fmriprep
      filters: {space: MNI152NLin6Asym, desc: preproc, suffix: bold, extension: .nii.gz}
    - name: parcellate
      action: parcellate_timeseries
      inputs: {timeseries: bold, atlas: atlas}
      parameters: {statistics: [mean]}
      write_outputs: true

Node keys
=========

.. list-table::
   :header-rows: 1
   :widths: 18 18 64

   * - Key
     - Applies to
     - Meaning
   * - ``name``
     - all nodes
     - Required. Unique within the spec. Other nodes refer to the node by this name.
   * - ``action``
     - all nodes
     - Required. One of the actions listed below.
   * - ``dataset``
     - selection
     - Required. A name given to ``--datasets``.
   * - ``filters``
     - selection
     - A mapping of entity filters (see :ref:`spec-selection`).
   * - ``exclude``
     - selection
     - A list of filter mappings. A file that matches any of them is dropped.
   * - ``inputs``
     - processing
     - Required. A mapping from each of the action's *roles* to the name of the node that
       supplies it.
   * - ``parameters``
     - processing
     - A mapping of the action's parameters. An unknown parameter is an error.
   * - ``desc``
     - processing
     - A label added to the ``desc-`` entity of the node's outputs (see :doc:`outputs`).
       Use it to tell apart two nodes that would otherwise write the same file name.
   * - ``write_outputs``
     - processing
     - ``true`` to write the node's products to the output directory. Default ``false``.

Validation
==========

The spec is checked before any data are read.
All problems are reported together.
*BDT* checks that:

- node names are unique and every action is known;
- selection nodes use only selection keys, and processing nodes only processing keys;
- every ``dataset:`` is one of the ``--datasets`` names;
- every name under ``inputs:`` is a node in the spec, and the graph has no cycles;
- every required role is wired, no unknown role is used,
  and each role receives a kind of data it accepts
  (for example, ``functional_connectivity`` accepts a parcellated time series, not a dense one);
- every parameter is one the action accepts;
- no node under ``dataset`` depends on a node under ``nodes``.

The kind of data a ``select_data`` node produces is inferred from its ``extension`` and ``suffix``
filters.
When the filters do not settle it, the check on that connection is skipped.


.. _spec-selection:

***************
Selection nodes
***************

There are two selection actions.
``select_data`` selects derivative files.
``select_atlases`` selects atlas files, and its output is always treated as an atlas.
They are otherwise identical.

Filters
=======

``filters`` keys are PyBIDS_ entity names, not file-name keys:
``subject``, ``session``, ``task``, ``run``, ``acquisition``, ``space``, ``template``,
``atlas``, ``scale``, ``res``, ``den``, ``hemi``, ``model``, ``param``, ``statistic``,
``desc``, ``bundle``, ``suffix``, ``extension``, ``datatype``, and so on.
In a BIDS-Atlas dataset the space of an atlas is its ``template`` (the ``tpl-`` entity).

A filter value can be:

- a single value, which must match exactly (``suffix: bold``);
- a list, any member of which may match (``suffix: [white, pial, midthickness]``);
- ``Query.NONE``, which requires the entity to be absent;
- ``Query.ANY``, which requires the entity to be present with any value
  (``Query.ALL`` is accepted as another spelling of ``Query.ANY``).

``Query`` values may also appear inside a list:
``bundle: [Query.NONE, AF]`` matches files with no ``bundle-`` entity and files with ``bundle-AF``.

``Query.NONE`` is how to pick the file *without* a ``desc-`` entity
when sibling files with a ``desc-`` exist:

.. code-block:: yaml

    - name: load_cbf
      action: select_data
      dataset: aslprep
      filters:
        suffix: cbf
        extension: .nii.gz
        space: MNI152NLin6Asym
        desc: Query.NONE

JSON sidecars are ignored unless the ``extension`` filter asks for them.
For a node under ``nodes``, the current subject is added to the filters automatically,
unless the dataset has no subjects (as with a standard-space atlas dataset).

A selection node that matches no files stops the run with a ``SelectionError``.


.. _spec-fan-out:

Multiple matches: fan-out and grouping
======================================

A selection node may match more than one file.
What happens next depends on the roles that consume it.

**Fan-out.**
Most roles take one file at a time.
*BDT* runs the whole pipeline once for each combination of the files matched by such selections
(the Cartesian product).
A node that selects three BOLD runs, combined with a node that selects two atlases,
gives six runs of the pipeline and six sets of outputs.
Make the filters as narrow as the analysis needs,
because every additional match multiplies the work.

**Grouping.**
Some roles take a set of files as one unit:
the left and right hemisphere surfaces, or the per-bundle tractograms of one subject.
A selection is passed whole, as a list, when *every* role that consumes it is a grouped role.
The grouped roles are marked in the action descriptions below.


****************
Processing nodes
****************

Each action has named input **roles**.
Under ``inputs``, each role is given the name of a selection node or of another processing node.

Statistics
==========

``parcellate_timeseries`` and ``parcellate_scalar`` take a ``statistics`` parameter:
a list of the summaries to compute over each parcel's voxels or vertices.
The default is ``[mean]``.
The supported values are ``mean``, ``median``, ``sum``, ``minimum``, ``maximum``,
``standard_deviation``, and ``variance``.
The standard deviation and variance are population moments (``ddof=0``).
A statistic may not be listed twice.

A probabilistic atlas (a 4D NIfTI with one volume per region, or a CIFTI ``dscalar``)
weights each voxel or vertex, and a weighted summary is defined only for
``mean`` and ``standard_deviation``.

Coverage
========

Both parcellation actions compute a coverage value for each parcel and set a parcel to ``n/a``
when its coverage is below ``min_coverage`` (default ``0.5``).
Coverage is defined differently for the two kinds of data:

- For volumetric data, coverage is the fraction of the parcel that lies inside the brain mask.
  The data are not consulted.
  *BDT* finds the ``desc-brain`` mask that belongs to the data file
  (same space, session, and acquisition entities) in the ``--datasets``;
  if it cannot find exactly one, the run stops.
- For CIFTI data, coverage is the fraction of the parcel's vertices that carry data
  (not zero or ``NaN`` across the whole file).

Coverage values are therefore comparable only within one kind of data.

Atlases
=======

An atlas image needs a labels TSV next to it, with ``index`` and ``name`` columns.
*BDT* looks for a TSV with the same file-name stem as the image,
then for one without the ``den-`` or ``res-`` entity.
A missing labels file is an error.

When the atlas and the data are in different spaces,
the atlas is resampled onto the data's grid (see :doc:`spaces`).


``parcellate_timeseries``
=========================

Summarize a time series over the parcels of an atlas.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Role
     - Accepts
   * - ``timeseries``
     - A 4D NIfTI series or a CIFTI ``dtseries``.
   * - ``atlas``
     - A ``select_atlases`` node, or a node that produces an atlas (``tractogram_to_pseg``).
       A 3D label image, a 4D image with one volume per region, a CIFTI ``dlabel``,
       or a CIFTI ``dscalar`` (probabilistic).

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Parameter
     - Default
     - Meaning
   * - ``statistics``
     - ``[mean]``
     - Summaries to compute. One output file per statistic.
   * - ``min_coverage``
     - ``0.5``
     - Parcels with less coverage are set to ``n/a``.

Volumetric data with a 3D label atlas are parcellated with Nilearn_'s ``NiftiLabelsMasker``.
CIFTI data with a ``dlabel`` atlas are parcellated with ``wb_command -cifti-parcellate``.
Probabilistic atlases are handled in Python as weighted summaries.

Outputs: a ``timeseries`` TSV per statistic, a ``.ptseries.nii`` per statistic when the input is
CIFTI and the atlas is a ``dlabel``, and a coverage file.


``parcellate_scalar``
=====================

Summarize a scalar map over the parcels of an atlas.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Role
     - Accepts
   * - ``scalar``
     - A 3D NIfTI map, a CIFTI ``dscalar``, or the output of ``resample_surface_scalar``.
   * - ``atlas``
     - As for ``parcellate_timeseries``.

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Parameter
     - Default
     - Meaning
   * - ``statistics``
     - ``[mean]``
     - Summaries to compute. All of them go into one table, one column each.
   * - ``min_coverage``
     - ``0.5``
     - Parcels with less coverage are set to ``n/a``.

Outputs: one tidy TSV (a row per parcel) that keeps the suffix and entities of the source map,
a ``.pscalar.nii`` per statistic when the input is CIFTI and the atlas is a ``dlabel``,
and a coverage file.


``functional_connectivity``
===========================

Correlate the parcel time series produced by a ``parcellate_timeseries`` node.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Role
     - Accepts
   * - ``timeseries``
     - A ``parcellate_timeseries`` node. A dense time series is rejected at validation.

This action has no working parameters.
(``xdf_covariance`` is accepted by the validator but has no effect.)

A parcellated CIFTI series is correlated with ``wb_command -cifti-correlation``;
a parcellated TSV is correlated in Python.
The measure is the Pearson correlation.

If the upstream node computed several statistics, the correlation uses the **first** one in its
``statistics`` list, and a log message says which.

Outputs: a ``relmat`` TSV, and a ``.pconn.nii`` when the input is a CIFTI ``ptseries``.


``map_scalar_to_surface``
=========================

Sample a volumetric scalar map onto a subject's cortical surfaces.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Role
     - Accepts
   * - ``scalar``
     - A 3D NIfTI map.
   * - ``surfaces``
     - *Grouped.* The subject's left and right ``white``, ``pial``, and ``midthickness``
       surfaces (``.surf.gii``), selected by one node.

For each hemisphere, the volume is sampled between the white and pial surfaces onto the
midthickness mesh (``wb_command -volume-to-surface-mapping -ribbon-constrained``),
and small holes are filled (``-metric-dilate``).

If the scalar and the surfaces are in different spaces, the surface vertices are moved into the
scalar's space first.
The only supported case is surfaces in ``T1w`` space and a scalar in ``ACPC`` space
(QSIPrep_/QSIRecon_ outputs); see :ref:`spaces-acpc`.
Any other pair of spaces is an error.

The result is a pair of per-hemisphere metrics on the subject's native mesh.
It is meant to feed ``resample_surface_scalar``.
(``source_space`` is accepted by the validator but has no effect.)


``resample_surface_scalar``
===========================

Resample a per-hemisphere surface scalar from the subject's native mesh to fsLR,
and combine the hemispheres into one CIFTI ``dscalar``.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Role
     - Accepts
   * - ``surface_scalar``
     - *Grouped.* The left and right metrics (``.shape.gii`` or ``.func.gii``, for example
       cortical thickness), or a ``map_scalar_to_surface`` node.
   * - ``surfaces``
     - *Grouped.* The subject's left and right native ``midthickness`` surfaces.

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Parameter
     - Default
     - Meaning
   * - ``target_density``
     - ``32k``
     - Density of the fsLR mesh to resample to.

Besides the files wired to its roles, the action looks up two files per hemisphere in the dataset
that supplies ``surfaces``: the ``space-fsLR_desc-msmsulc`` registration sphere and the subject's
``space-fsLR`` midthickness surface at the target density.
sMRIPrep_ and fMRIPrep_ write both when run with CIFTI outputs.
The fsLR sphere and the medial-wall mask come from TemplateFlow_.

Resampling uses ``wb_command -metric-resample`` with the ``ADAP_BARY_AREA`` method.
The output has the medial wall removed.
(``target_space`` is accepted by the validator but has no effect; the target is always fsLR.)

Output: a ``space-fsLR_den-91k`` ``.dscalar.nii`` that keeps the suffix of the source.


``tractogram_to_pseg``
======================

Turn a subject's bundle tractograms into an atlas: a 4D segmentation with one volume per bundle.

.. warning::

   This action calls MRtrix3_'s ``tckmap``, which is not in the *BDT* container image.
   It runs only where ``tckmap`` is on the ``PATH``.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Role
     - Accepts
   * - ``tractograms``
     - *Grouped.* One ``.tck.gz`` file per bundle, each carrying a ``bundle-`` entity.
   * - ``reference``
     - A single image that defines the output voxel grid, in the same space as the tractograms.

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Parameter
     - Default
     - Meaning
   * - ``threshold``
     - none
     - When set, each volume is binarized at ``value > threshold`` and the output is a ``dseg``.
       When absent, the output is a ``probseg``.
   * - ``atlas``
     - none
     - The ``atlas-`` label for the result and for everything parcellated with it.
       Required when the tractograms are one file per bundle.
       It is inferred only when the source files carry a ``bundles-`` entity.

Each bundle becomes a track-density image on the reference grid.
The images are scaled to a maximum of 1 and stacked.
A labels TSV lists the bundles in volume order.

The result can be wired to the ``atlas`` role of ``parcellate_scalar`` or
``parcellate_timeseries``.

Outputs: a 4D ``probseg`` or ``dseg`` NIfTI and its labels TSV.


``parcellate_scalar_as_tract_profile``
======================================

Sample a scalar map along each bundle to get an along-tract profile.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Role
     - Accepts
   * - ``scalar``
     - A 3D NIfTI map.
   * - ``bundles``
     - *Grouped.* One ``.tck.gz`` file per bundle.

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Parameter
     - Default
     - Meaning
   * - ``n_nodes``
     - ``100``
     - Number of points each streamline is resampled to.

The scalar is read at the streamlines' world coordinates,
and the mean and standard deviation across streamlines are computed at each node.
If the scalar is in a different space from the bundles,
the scalar is resampled into the bundles' space first (see :doc:`spaces`).
The ``statistics`` parameter is not accepted.

Output: a ``tractprofile`` TSV with ``bundle``, ``node``, ``mean``, and ``std`` columns.


.. _spec-planned:

*******************
Planned actions
*******************

The following actions are registered, so a spec that uses them passes validation,
but they are **not implemented**.
A run that includes one of them stops with ``NotImplementedError``.

- ``cortical_depth_profile``
- ``wm_depth_profile``
- ``resample_subcortical``
- ``assemble_cifti``
- ``map_scalar_to_streamlines``
- ``tract2region``
- ``region2region``
- ``atlas_union``
- ``atlas_intersect``
- ``atlas_outer_product``
