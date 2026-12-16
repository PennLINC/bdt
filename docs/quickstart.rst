.. include:: links.rst

.. _quickstart:

##########
Quickstart
##########

This page walks through one complete run:
parcellating preprocessed BOLD data and a cerebral blood flow (CBF) map with a volumetric atlas,
and computing a functional connectivity matrix.


**************
What you need
**************

- A BIDS dataset (``/data/bids``).
  *BDT* does not read data from it;
  it is recorded in the output ``dataset_description.json`` as the raw dataset.
- An fMRIPrep_ derivatives dataset (``/data/derivatives/fmriprep``) containing
  ``space-MNI152NLin6Asym`` preprocessed BOLD series and the matching ``desc-brain`` masks.
- An ASLPrep_ derivatives dataset (``/data/derivatives/aslprep``) containing a
  ``space-MNI152NLin6Asym`` CBF map and the matching ``desc-brain`` mask.
- A BIDS-Atlas dataset (``/data/atlases/AtlasPack``) containing the atlas image and,
  next to it, the atlas's labels TSV (``index`` and ``name`` columns).


********
The spec
********

Save the following as ``nifti_parcellate.yml``.
The ``dataset:`` list holds nodes that do not depend on the participant (here, the atlas);
the ``nodes:`` list holds nodes that run once per participant.
See :doc:`spec` for the full grammar.

.. code-block:: yaml

    dataset:
    - name: atlas_4s456
      action: select_atlases
      dataset: atlases
      filters:
        atlas: 4S456Parcels
        template: MNI152NLin2009cAsym
        extension: .nii.gz

    nodes:
    - name: load_bold
      action: select_data
      dataset: fmriprep
      filters:
        space: MNI152NLin6Asym
        desc: preproc
        suffix: bold
        extension: .nii.gz

    - name: load_cbf
      action: select_data
      dataset: aslprep
      filters:
        space: MNI152NLin6Asym
        suffix: cbf
        extension: .nii.gz
        # ASLPrep also writes desc-basil, desc-score, and other CBF variants.
        # Query.NONE keeps only the file with no desc entity.
        desc: Query.NONE

    - name: parcellate_bold
      action: parcellate_timeseries
      inputs:
        timeseries: load_bold
        atlas: atlas_4s456
      parameters:
        min_coverage: 0.5
        statistics:
        - mean
      write_outputs: true

    - name: connectivity_bold
      action: functional_connectivity
      inputs:
        timeseries: parcellate_bold
      write_outputs: true

    - name: parcellate_cbf
      action: parcellate_scalar
      inputs:
        scalar: load_cbf
        atlas: atlas_4s456
      parameters:
        min_coverage: 0.5
        statistics:
        - mean
        - standard_deviation
      write_outputs: true

The atlas is in ``MNI152NLin2009cAsym`` and the data are in ``MNI152NLin6Asym``.
*BDT* notices the difference and resamples the atlas onto each data file's grid,
using the TemplateFlow_ transform between the two templates (see :doc:`spaces`).


***********
The command
***********

Each ``--datasets`` name must match a ``dataset:`` value used in the spec.

.. code-block:: bash

    bdt /data/bids /data/derivatives/bdt participant \
        --spec nifti_parcellate.yml \
        --participant-label 01 \
        --datasets \
            fmriprep=/data/derivatives/fmriprep \
            aslprep=/data/derivatives/aslprep \
            atlases=/data/atlases/AtlasPack \
        --work-dir /scratch/bdt-work \
        --stop-on-first-crash

To run the same thing with the container image, see :doc:`installation`.


*************
What you get
*************

For a subject with one resting-state run, the output directory contains
(see :doc:`outputs` for the naming rules):

.. code-block:: text

    /data/derivatives/bdt/
        dataset_description.json
        sub-01/
            func/
                sub-01_task-rest_space-MNI152NLin6Asym_atlas-4S456Parcels_stat-mean_desc-preproc_timeseries.tsv
                sub-01_task-rest_space-MNI152NLin6Asym_atlas-4S456Parcels_stat-mean_desc-preproc_timeseries.json
                sub-01_task-rest_space-MNI152NLin6Asym_atlas-4S456Parcels_stat-coverage_desc-preproc_boldmap.tsv
                sub-01_task-rest_space-MNI152NLin6Asym_atlas-4S456Parcels_stat-coverage_desc-preproc_boldmap.json
                sub-01_task-rest_space-MNI152NLin6Asym_atlas-4S456Parcels_stat-pearsoncorrelation_desc-preproc_relmat.tsv
                sub-01_task-rest_space-MNI152NLin6Asym_atlas-4S456Parcels_stat-pearsoncorrelation_desc-preproc_relmat.json
            perf/
                sub-01_space-MNI152NLin6Asym_atlas-4S456Parcels_cbf.tsv
                sub-01_space-MNI152NLin6Asym_atlas-4S456Parcels_cbf.json
                sub-01_space-MNI152NLin6Asym_atlas-4S456Parcels_stat-coverage_map.tsv
                sub-01_space-MNI152NLin6Asym_atlas-4S456Parcels_stat-coverage_map.json

If ``load_bold`` matches several files for a subject (several tasks or runs),
*BDT* runs the pipeline once per file and writes one set of outputs for each.
