# Manuscript sources and publication

The authoritative scientific narrative is [MESH foundations](mesh-foundations/index.qmd). [MESH-UV](mesh-uv/index.qmd) is a separate application. The proposition registry supplies stable identifiers and test links; any change in claims should be synchronized with it.

## Render locally

Install [Quarto](https://quarto.org/docs/get-started/), a LaTeX distribution (e.g. `quarto install tinytex`), and Inkscape for SVG-to-PDF conversion. Run from the repository root:

```sh
python -m pip install -r figures/requirements.txt
python figures/generate.py
quarto check
quarto render
```

Expected PDF outputs are under `_output/manuscripts/mesh-foundations/` and `_output/manuscripts/mesh-uv/`. Quarto numbers headings, figures, equations and citations. The shared BibTeX bibliography is in `literature/references.bib`. Confirm the output paths, links, figure conversion, page breaks and reference formatting after the first render. The generated vector figures are required by the application manuscript. A successful build and visual inspection must be confirmed before distribution.

Use a fixed Quarto/TeX version and record it for formal releases. Do not distribute an unreviewed draft as a validated finding. PDF releases should include the exact source commit and version.

