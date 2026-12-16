BDT: The BIDS Derivatives Transformer
=====================================

BDT is a BIDS App that post-processes BIDS derivatives.
It takes the outputs of pipelines such as fMRIPrep, ASLPrep, XCP-D, QSIPrep, and QSIRecon,
together with atlases stored in BIDS-Atlas datasets,
and runs a pipeline that the user describes in a YAML spec file:
a graph of nodes that select files and nodes that process them.

The current release can parcellate time series and scalar maps (NIfTI or CIFTI),
compute functional connectivity from parcellated time series,
map volumetric scalars onto cortical surfaces,
resample surface scalars to fsLR,
build bundle segmentations from tractograms,
and sample scalars along bundles.

BDT is developed by PennLINC and builds on NiPreps libraries
(Nipype, NiWorkflows, PyBIDS, nitransforms, TemplateFlow).
It is alpha software: the spec format and the output names may change between releases.

- Documentation: https://bids-derivative-transformer.readthedocs.io
- Source code and issue tracker: https://github.com/PennLINC/bdt

License
-------

BDT is licensed under the Apache License, Version 2.0.
You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
