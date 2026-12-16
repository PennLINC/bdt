#!/usr/bin/env python
"""Cache the TemplateFlow files BDT needs, so that the container runs without network access.

BDT reads two kinds of TemplateFlow files:

- the fsLR meshes used by ``resample_surface_scalar`` (registration spheres and the
  medial-wall ROIs), and
- transforms between standard spaces, used when an atlas and the data are in different
  templates.

Only the transforms between ``MNI152NLin2009cAsym`` and ``MNI152NLin6Asym`` are cached here.
BDT downloads any other transform the first time a specification needs it.
"""

import argparse
import os


def fetch_fsLR():
    """Fetch the fsLR spheres and medial-wall ROIs.

    Expected templates:

    tpl-fsLR/tpl-fsLR_den-32k_hemi-{L,R}_sphere.surf.gii
    tpl-fsLR/tpl-fsLR_den-32k_hemi-{L,R}_desc-nomedialwall_dparc.label.gii
    """
    tf.get('fsLR', density='32k', space=None, suffix='sphere', extension='.surf.gii')
    tf.get(
        'fsLR',
        density='32k',
        desc='nomedialwall',
        suffix='dparc',
        extension='.label.gii',
    )


def fetch_MNI_transforms():
    """Fetch the transforms between MNI152NLin2009cAsym and MNI152NLin6Asym.

    Expected templates:

    tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_from-MNI152NLin6Asym_mode-image_xfm.h5
    tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_from-MNI152NLin2009cAsym_mode-image_xfm.h5
    """
    tf.get(
        'MNI152NLin2009cAsym',
        mode='image',
        suffix='xfm',
        extension='.h5',
        **{'from': 'MNI152NLin6Asym'},
    )
    tf.get(
        'MNI152NLin6Asym',
        mode='image',
        suffix='xfm',
        extension='.h5',
        **{'from': 'MNI152NLin2009cAsym'},
    )


def fetch_all():
    fetch_fsLR()
    fetch_MNI_transforms()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Helper script for pre-caching the templates required to run BDT',
    )
    parser.add_argument(
        '--tf-dir',
        type=os.path.abspath,
        help=(
            'Directory to save templates in. '
            'If not provided, templates will be saved to `${HOME}/.cache/templateflow`.'
        ),
    )
    opts = parser.parse_args()

    # set envvar (if necessary) prior to templateflow import
    if opts.tf_dir is not None:
        os.environ['TEMPLATEFLOW_HOME'] = opts.tf_dir

    import templateflow.api as tf

    fetch_all()
