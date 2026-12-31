"""Sphinx configuration for the Sciax documentation."""

from importlib.metadata import version as package_version
from typing import Any

from sphinx.application import Sphinx

project = "Sciax"
author = "Abhas Deva"
copyright = "2026, Abhas Deva"
version = release = package_version("sciax")

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_design",
]
exclude_patterns = ["_build"]

html_theme = "sphinx_book_theme"
html_title = "Sciax"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_favicon = "_static/icon.svg"
html_theme_options = {
    "logo": {
        "image_light": "_static/logo-light.svg",
        "image_dark": "_static/logo-dark.svg",
        "alt_text": "Sciax",
    },
    "repository_url": "https://github.com/abhasdeva/sciax",
    "use_repository_button": True,
    "navbar_persistent": [],  # the sidebar already has a search box
    # The home page has no contents on the right, so that its banner is wide.
    "secondary_sidebar_items": {"**": ["page-toc"], "index": []},
}

# Run the code in every page, and stop if any of it fails.
nb_execution_mode = "force"
nb_execution_raise_on_error = True
nb_execution_timeout = 120  # seconds for each cell
nb_merge_streams = True  # show printed lines together in one box
myst_enable_extensions = ["colon_fence", "dollarmath"]

# Docstrings use single backticks for code and describe types in words.
default_role = "code"
autodoc_typehints = "none"


def mark_examples(
    app: Sphinx, what: str, name: str, obj: Any, options: Any, lines: list[str]
) -> None:
    """Show the example that ends a docstring as code."""
    if "Example:" in lines:
        start = lines.index("Example:") + 1
        code = [f"    {line}" for line in lines[start:]]
        lines[start:] = ["    .. code-block:: python", "", *code]


def setup(app: Sphinx) -> None:
    """Register the hook, which has to run before napoleon reads the sections."""
    app.connect("autodoc-process-docstring", mark_examples, priority=400)
