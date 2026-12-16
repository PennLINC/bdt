# BDT documentation build configuration file.
#
# This file is executed with the current directory set to its containing dir.
#
# Notes on BDT-specific style:
# 1. For rst headings, we use the following convention, based on
#    https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html#sections:
#        # with overline, for parts
#        * with overline, for chapters
#        = for sections
#        - for subsections
#        ^ for subsubsections
#        " for paragraphs

import os
import sys

import bdt

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here.
sys.path.append(os.path.abspath('sphinxext'))

from github_link import make_linkcode_resolve  # noqa: E402

# -- General configuration ------------------------------------------------

needs_sphinx = '4.2.0'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.coverage',
    'sphinx.ext.doctest',
    'sphinx.ext.intersphinx',
    'sphinx.ext.linkcode',
    'sphinx.ext.mathjax',
    'sphinx.ext.napoleon',
    'sphinxarg.ext',  # argparse extension
    'sphinxcontrib.apidoc',
    'sphinxcontrib.bibtex',
]

templates_path = ['_templates']

# -----------------------------------------------------------------------------
# Napoleon settings
# -----------------------------------------------------------------------------
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = False
napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = True
napoleon_use_ivar = True
napoleon_use_keyword = True
napoleon_use_rtype = True
napoleon_preprocess_types = False
napoleon_type_aliases = None
napoleon_attr_annotations = True
napoleon_use_param = False
napoleon_custom_sections = [
    ('Inputs', 'Parameters'),
    ('Outputs', 'Parameters'),
    ('Attributes', 'Parameters'),
    ('Mandatory Inputs', 'Parameters'),
    ('Optional Inputs', 'Parameters'),
]

# -----------------------------------------------------------------------------
# sphinxcontrib-apidoc
# -----------------------------------------------------------------------------
apidoc_module_dir = '../src/bdt'
apidoc_output_dir = 'api'
# ``config.py`` is documented by hand in api.rst: its module docstring already holds
# ``autoclass`` directives, so apidoc's ``:members:`` would describe every class twice.
apidoc_excluded_paths = [
    'conftest.py',
    '*/tests/*',
    'tests/*',
    'data/*',
    '_version.py',
    'config.py',
]
apidoc_separate_modules = True
apidoc_extra_args = ['--module-first', '-d 1', '-T']

# The suffix(es) of source filenames.
source_suffix = '.rst'

# The master toctree document.
master_doc = 'index'

# General information about the project.
project = 'BDT'
author = 'The BDT developers'
copyright = f'2026-, {author}'

# The version info for the project you're documenting, acts as replacement for
# |version| and |release|, also used in various other places throughout the
# built documents.
version = bdt.__version__
release = bdt.__version__

language = 'en'

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# ``dev`` and ``superpowers`` hold internal design notes, not user documentation.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'dev', 'superpowers']

pygments_style = 'default'

todo_include_todos = False

# -----------------------------------------------------------------------------
# sphinxcontrib-bibtex
# -----------------------------------------------------------------------------
bibtex_bibfiles = ['../src/bdt/data/boilerplate.bib']
bibtex_style = 'unsrt'
bibtex_reference_style = 'author_year'
bibtex_footbibliography_header = ''

# -- Options for HTML output ----------------------------------------------

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
htmlhelp_basename = 'bdt_doc'

# -- Options for LaTeX output ---------------------------------------------

latex_elements = {}
latex_documents = [
    (master_doc, 'bdt.tex', 'BDT Documentation', author, 'manual'),
]

# -- Options for manual page output ---------------------------------------

man_pages = [(master_doc, 'bdt', 'BDT Documentation', [author], 1)]

# -- Options for Texinfo output -------------------------------------------

texinfo_documents = [
    (
        master_doc,
        'BDT',
        'BDT Documentation',
        author,
        'BDT',
        'Parcellate and transform BIDS derivatives with a YAML-defined node graph.',
        'Miscellaneous',
    ),
]

# The following is used by sphinx.ext.linkcode to provide links to GitHub.
# The package lives under ``src/``, so the path needs that prefix.
_linkcode_resolve = make_linkcode_resolve(
    'bdt',
    'https://github.com/PennLINC/bdt/blob/{revision}/src/{package}/{path}#L{lineno}',
)


def linkcode_resolve(domain, info):
    """Resolve a source link, or return None when the object has no source location.

    Dataclass fields without a default (e.g. ``Match.entities``) are documented as
    attributes but are not attributes of the class, so ``github_link`` cannot look
    them up and raises ``AttributeError``.
    """
    try:
        return _linkcode_resolve(domain, info)
    except AttributeError:
        return None


# Links to external libraries' API documentation for intersphinx linking.
intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'pandas': ('https://pandas.pydata.org/pandas-docs/stable/', None),
    'bids': ('https://bids-standard.github.io/pybids/', None),
    'nibabel': ('https://nipy.org/nibabel/', None),
    'nilearn': ('https://nilearn.github.io/stable/', None),
    'nipype': ('https://nipype.readthedocs.io/en/latest/', None),
    'niworkflows': ('https://www.nipreps.org/niworkflows/', None),
    'templateflow': ('https://www.templateflow.org/python-client', None),
}

suppress_warnings = ['image.nonlocal_uri']


def setup(app):
    """Add extra formatting files."""
    app.add_css_file('theme_overrides.css')
