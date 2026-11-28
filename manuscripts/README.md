# Manuscript sources and publication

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

Use a fixed Quarto/TeX version and record it for formal releases. Do not distribute an unreviewed draft as a validated finding. PDF releases should include the exact source commit and version.

