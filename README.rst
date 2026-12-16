#######################################
*BDT*: The BIDS Derivatives Transformer
#######################################

.. image:: https://img.shields.io/badge/Source%20Code-pennlinc%2Fbdt-purple
   :target: https://github.com/PennLINC/bdt
   :alt: GitHub Repository

.. image:: https://readthedocs.org/projects/bids-derivative-transformer/badge/?version=latest
   :target: https://bids-derivative-transformer.readthedocs.io/en/latest/?badge=latest
   :alt: Documentation

.. image:: https://img.shields.io/badge/docker-pennlinc/bdt-brightgreen.svg?logo=docker&style=flat
   :target: https://hub.docker.com/r/pennlinc/bdt/tags/
   :alt: Docker

.. image:: https://circleci.com/gh/PennLINC/bdt.svg?style=svg
   :target: https://circleci.com/gh/PennLINC/bdt
   :alt: Test Status

.. image:: https://codecov.io/gh/PennLINC/bdt/branch/main/graph/badge.svg
   :target: https://codecov.io/gh/PennLINC/bdt
   :alt: Codecov

.. image:: https://img.shields.io/badge/License-Apache--2.0-blue.svg
   :target: https://opensource.org/licenses/Apache-2.0
   :alt: License

*BDT* is a BIDS App that post-processes BIDS derivatives.
It takes the outputs of pipelines such as fMRIPrep, ASLPrep, XCP-D, QSIPrep, and QSIRecon,
together with atlases stored in BIDS-Atlas datasets,
and runs a pipeline that the user describes in a YAML *spec* file:
a graph of nodes that select files and nodes that process them.

The current release can:

- parcellate time series and scalar maps (NIfTI or CIFTI) with discrete or probabilistic atlases,
  warping the atlas into the data's space when the two differ;
- compute functional connectivity from parcellated time series;
- map volumetric scalars onto cortical surfaces and resample surface scalars to fsLR;
- build bundle segmentations from tractograms and sample scalars along bundles.

*BDT* is developed by `PennLINC <https://www.pennlinc.io>`__ and builds on
`NiPreps <https://www.nipreps.org>`__ libraries (Nipype, NiWorkflows, PyBIDS, nitransforms, TemplateFlow).
It is alpha software: the spec format and the output names may change between releases.


*****
Usage
*****

Every input dataset is given a name with ``--datasets``,
and the spec refers to the datasets by those names::

    bdt /data/bids /data/derivatives/bdt participant \
        --datasets \
            fmriprep=/data/derivatives/fmriprep \
            atlases=/data/atlases/AtlasPack \
        --spec my_spec.yml \
        --participant-label 01 \
        --work-dir /scratch/bdt-work

A minimal spec that parcellates preprocessed BOLD data and computes a correlation matrix:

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
      write_outputs: true
    - name: connectivity
      action: functional_connectivity
      inputs: {timeseries: parcellate}
      write_outputs: true


*************
Documentation
*************

The full documentation, including the spec reference and a description of the outputs,
is at https://bids-derivative-transformer.readthedocs.io.

Questions and bug reports go to the
`issue tracker <https://github.com/PennLINC/bdt/issues>`__.


*******
License
*******

*BDT* is licensed under the Apache License, Version 2.0.
