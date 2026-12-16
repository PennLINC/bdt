.. include:: links.rst

.. _installation:

############
Installation
############

*BDT* can be run from its container image or from a Python environment.
The container is the recommended route, because it bundles the non-Python tools that *BDT* calls.


***************
Container image
***************

Images are published on `Docker Hub`_ as ``pennlinc/bdt``:

.. code-block:: bash

    docker pull pennlinc/bdt:<version>

The image's entry point is the ``bdt`` command, so arguments follow the image name.
Every dataset, the spec file, the output directory, and the working directory must be mounted:

.. code-block:: bash

    docker run --rm -ti \
        -v /data/bids:/bids:ro \
        -v /data/derivatives/fmriprep:/fmriprep:ro \
        -v /data/atlases/AtlasPack:/atlases:ro \
        -v /data/specs:/specs:ro \
        -v /data/derivatives/bdt:/out \
        -v /scratch/bdt-work:/work \
        pennlinc/bdt:<version> \
        /bids /out participant \
        --datasets fmriprep=/fmriprep atlases=/atlases \
        --spec /specs/my_spec.yml \
        --work-dir /work

With Apptainer or Singularity, build an image from Docker Hub and bind the same directories:

.. code-block:: bash

    apptainer build bdt-<version>.sif docker://pennlinc/bdt:<version>

    apptainer run --cleanenv \
        -B /data/bids:/bids:ro \
        -B /data/derivatives/fmriprep:/fmriprep:ro \
        -B /data/atlases/AtlasPack:/atlases:ro \
        -B /data/specs:/specs:ro \
        -B /data/derivatives/bdt:/out \
        -B /scratch/bdt-work:/work \
        bdt-<version>.sif \
        /bids /out participant \
        --datasets fmriprep=/fmriprep atlases=/atlases \
        --spec /specs/my_spec.yml \
        --work-dir /work


What the image contains
=======================

- Python 3.12 and *BDT*'s Python dependencies, including Nipype_, PyBIDS_, Nilearn_,
  nitransforms_, and ANTsPy_.
- `Connectome Workbench`_ 2.0 (``wb_command``), used for CIFTI parcellation, CIFTI correlation,
  and surface mapping and resampling.
- ``giftirs``, used to apply transforms to surface vertices.
- ``trxrs``, a streamline tool that no implemented action calls yet.
- The TemplateFlow_ files *BDT* needs for the implemented actions:
  the fsLR 32k spheres and midthickness surfaces,
  and the transforms between ``MNI152NLin2009cAsym`` and ``MNI152NLin6Asym``.
  Any other TemplateFlow file is downloaded on demand,
  which requires network access and a writable TemplateFlow cache.

.. warning::

   MRtrix3_ is **not** in the image.
   The ``tractogram_to_pseg`` action calls MRtrix3's ``tckmap``,
   so it does not run in the container yet.
   To use that action, install *BDT* in an environment where ``tckmap`` is on the ``PATH``.

The image does not contain the ANTs command-line tools, FSL, FreeSurfer, or AFNI.
*BDT* does not call them.


******************
Python environment
******************

*BDT* requires Python 3.12 or newer.
Install it from the `GitHub repository`_:

.. code-block:: bash

    pip install git+https://github.com/PennLINC/bdt.git

The following tools must then be on the ``PATH`` for the actions that use them:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Tool
     - Needed by
   * - ``wb_command`` (`Connectome Workbench`_ 2.0)
     - ``parcellate_timeseries``, ``parcellate_scalar``, and ``functional_connectivity`` on CIFTI
       data; ``map_scalar_to_surface``; ``resample_surface_scalar``
   * - ``giftirs``
     - ``map_scalar_to_surface`` when the scalar and the surfaces are in different spaces
   * - ``tckmap`` (MRtrix3_)
     - ``tractogram_to_pseg``

Volumetric parcellation, volumetric functional connectivity, and
``parcellate_scalar_as_tract_profile`` need no external tool.
