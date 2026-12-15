# CMPS 364 final report (Team 2)

Team 2's final report (ownership, actions, events), in the course's conference template
(`CMPS364-Report-Template`: two columns, 10 pt, Times; layout unchanged). At most 8 pages, not counting
references and appendices. Team 1's report is in [`../final-team1/`](../final-team1).

Every number comes from a file in `docs/results/` or a run output; [`TRACEABILITY.md`](TRACEABILITY.md)
maps each one to its source. Figure 1 is TikZ; Figures 2–3 are vector PDFs drawn by
`scripts/make_figures.py` from the saved result JSON (CI refuses raster images).

## Build the PDF

- **Overleaf:** upload `main.tex`, `references.bib` and `figures/`, compiler pdfLaTeX.
- **Locally:** `tectonic -X compile main.tex`.

The PDF and the LaTeX build files are not committed (`.gitignore` in this folder).
