# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Sphinx configuration."""

import datetime
import os
import sys
import tomllib
from importlib import import_module

try:
    from sphinx_astropy.conf.v2 import *
except ImportError:
    print(
        "ERROR: the documentation requires the sphinx-astropy package to be installed"
    )
    sys.exit(1)

with open(os.path.join(os.path.dirname(__file__), "..", "pyproject.toml"), "rb") as f:
    project_metadata = tomllib.load(f)["project"]

highlight_language = "python3"
exclude_patterns.append("_templates")

project = project_metadata["name"]
author = project_metadata["authors"][0]["name"]
copyright = f"{datetime.datetime.now(datetime.UTC).year}, {author}"

import_module(project)
package = sys.modules[project]
version = package.__version__.split("-", 1)[0]
release = package.__version__
dev = "dev" in release

intersphinx_mapping.update(
    {
        "sympy": ("https://docs.sympy.org/latest/", None),
    }
)

html_title = project
htmlhelp_basename = project + "doc"
modindex_common_prefix = [f"{project}."]
html_theme_options.update(
    {
        "github_url": "https://github.com/m4opt/extrinsic",
        "use_edit_page_button": True,
    }
)
html_context = {
    "default_mode": "light",
    "to_be_indexed": ["stable", "latest"],
    "is_development": dev,
    "github_user": "m4opt",
    "github_repo": "extrinsic",
    "github_version": "main",
    "doc_path": "docs",
}

nitpicky = True
# Type aliases from numpy.typing and private modules have no pages to link to.
nitpick_ignore_regex = [
    ("py:class", r"numpy\._typing\..*"),
    ("py:class", r"numpy\.float64"),
    ("py:class", r"extrinsic\._\w+\.(Kernel|Method|Scale|Values)"),
]
