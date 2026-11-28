# Manuscript sources and rendering

The authoritative scientific narrative is [MESH foundations](mesh-foundations/index.qmd). [MESH-UV](mesh-uv/index.qmd) is a separate application. The proposition registry supplies stable identifiers and test links; any change in claims should be synchronized with it.

## Render locally

Install [Quarto](https://quarto.org/docs/get-started/), a LaTeX distribution (e.g. `quarto install tinytex`), and `rsvg-convert` for SVG-to-PDF conversion. The GitHub workflow pins Quarto and installs that converter through the Ubuntu package `librsvg2-bin`. Run from the repository root:

```sh
python -m pip install -r figures/requirements.txt
python figures/generate.py
python figures/generate_results.py
quarto check
quarto render
```

Expected PDF outputs are under `_output/manuscripts/mesh-foundations/` and `_output/manuscripts/mesh-uv/`. Quarto numbers headings, figures, equations and citations. The shared BibTeX bibliography is in `literature/references.bib`. The two figure generators produce mathematical illustrations and measured plots from the [audited snapshot](../results/verified/summary.json). The [computational audit](../research-notes/computational-audit.md) describes how to reproduce the snapshot. Each workflow artifact includes its source commit.

For reproducible PDF exports, record the Quarto and TeX versions and the exact source commit.


The mathematical supplement is the [explicit mathematical framework](../framework/mathematical-framework.md). The [simulation robustness and limitations](../research-notes/robustness-and-limitations.md) note documents the sensitivity checks behind the drafts.
