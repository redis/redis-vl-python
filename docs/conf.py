# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
sys.path.insert(0, os.path.abspath('.'))

print(f"Sphinx is using Python executable at: {sys.executable}", flush=True)
print(f"Python version: {sys.version}", flush=True)

# -- Project information -----------------------------------------------------

from redisvl import __version__

project = 'RedisVL'
copyright = '2024, Redis Inc.'
author = 'Redis Applied AI'
version = __version__

# The full version, including alpha/beta/rc tags
release = version


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.todo',
    'sphinx.ext.coverage',
    'sphinx.ext.imgmath',
    'sphinx.ext.viewcode',
    'sphinx.ext.githubpages',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    "sphinx_design",
    "sphinx_copybutton",
    "_extension.gallery_directive",
    "myst_nb",
    "sphinx_favicon",
    "sphinxcontrib.mermaid",
    "sphinx_llm.txt",
]


# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', "**.ipynb_checkpoints"]


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.
html_theme = "sphinx_book_theme"

# Pygments syntax highlighting style
pygments_style = "friendly"
pygments_dark_style = "monokai"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']
html_css_files = ["css/custom.css"]
html_title = "RedisVL"
html_logo = "_static/Redis_Favicon_32x32_Red.png"
html_favicon = "_static/Redis_Favicon_32x32_Red.png"

html_context = {
    "github_user": "redis",
    "github_repo": "redis-vl-python",
    "github_version": "main",
    "doc_path": "docs",
    "default_mode": "auto",
}

# This allows us to use ::: to denote directives, useful for admonitions
myst_enable_extensions = ["colon_fence"]
myst_heading_anchors = 3

# Route ```mermaid fenced blocks to the sphinxcontrib.mermaid directive so they
# render as diagrams on the docs site (they already render natively on GitHub).
myst_fence_as_directive = ["mermaid"]

# Sphinx Book Theme options
html_theme_options = {
    "repository_url": "https://github.com/redis/redis-vl-python",
    "use_repository_button": True,
    "use_edit_page_button": True,
    "use_source_button": True,
    "use_issues_button": True,
    "use_download_button": True,
    "use_fullscreen_button": True,
    "repository_branch": "main",
    "path_to_docs": "docs",
    "show_navbar_depth": 2,
    "navigation_depth": 4,
    "show_toc_level": 3,
    "home_page_in_toc": True,
    "logo": {
        "text": "Redis Vector Library",
        "image_light": "_static/Redis_Favicon_32x32_Red.png",
        "image_dark": "_static/Redis_Favicon_32x32_Red.png",
    },
}


autoclass_content = 'both'
add_module_names = False

nb_execution_mode = "off"

# -- Options for autosummary/autodoc output ------------------------------------
autosummary_generate = True
autodoc_typehints = "description"
autodoc_member_order = "groupwise"

# -- Options for autoapi -------------------------------------------------------
autoapi_type = "python"
autoapi_dirs = ["../src/redisvl"]
autoapi_keep_files = True
autoapi_root = "api"
autoapi_member_order = "groupwise"


# -- favicon options ---------------------------------------------------------

# see https://sphinx-favicon.readthedocs.io for more information about the
# sphinx-favicon extension

favicons = [
    # generic icons compatible with most browsers
    "Redis_Favicon_32x32_Red.png",
    "Redis_Favicon_16x16_Red.png",
    "Redis_Favicon_144x144_Red.png",
]


# -- llms.txt options ---------------------------------------------------------

# sphinx-llm (https://github.com/NVIDIA/sphinx-llm) writes /llms.txt (an index of
# every page with a one-line description), /llms-full.txt (all pages in one
# file), and a Markdown copy of each page next to its HTML (page.html.md). Page
# descriptions come from each page's ``html_meta`` description, falling back to
# its first paragraph, so new pages are picked up without editing a list here.
llms_txt_description = (
    "RedisVL (Redis Vector Library) is the Python client for building AI "
    "applications on Redis: vector, full-text and hybrid search indexes, semantic "
    "caching, embeddings caching, LLM message history, semantic routing, an `rvl` "
    "CLI, and an MCP server (`redisvl[mcp]`) that exposes existing Redis indexes "
    "to MCP clients. It targets Redis 8 and later."
)
llms_txt_full_build = True

# Read the Docs sets the canonical URL of the version being built, such as
# https://docs.redisvl.com/en/latest/. Using it makes the links in llms.txt
# absolute, so they resolve however a client reached the file, including through
# a redirect from the domain root. Local builds keep relative links.
markdown_http_base = os.environ.get("READTHEDOCS_CANONICAL_URL", "").rstrip("/")

# The Markdown build has no writer for page <meta> tags, sphinx-design card
# titles or Mermaid diagrams, so it drops them from the Markdown copy. The HTML
# page keeps them, and the warnings would repeat on every build, so silence them.
# Diagrams added later appear only in HTML unless their prose describes them.
# Separately, sphinx-llm 1.1.0 writes same-page anchor links such as
# [text](#heading) as empty links in the Markdown copy; links to another page,
# with or without an anchor, are kept.
llms_txt_suppress_unknown_node_warnings = ["meta", "PassthroughTextElement", "mermaid"]
