# CMPS 364 final report (Team 1)

Team 1's final report, in the course's conference template (`CMPS364-Report-Template`: two columns,
10 pt, Times). Do not change the layout. The rubric allows **at most 8 pages**, not counting references and
appendices. Required sections: Abstract, Introduction, Related Work, Methodology, Experiments,
Analysis and Discussion, Conclusion and References. Required appendices: Contribution Statement and
AI Use Statement. A missing appendix costs 5 points.

## Fill your part

Open items are red `\todo{...}` marks in `main.tex`. Search for `\todo`, replace the mark with your
text, and recompile. The main text currently ends on page 6, so there is room for about one page
more.

| Who | What |
|---|---|
| Nour | Active-learning results (Section 4.3 and one sentence in Section 5); your line in Appendix A |
| Ward | AWS throughput and cost per video-minute (Section 4.3, "End-to-end system"); your line in Appendix A |
| Rozan | Check Tables 2–3 and your line in Appendix A |

Every number in the report comes from a file in `docs/results/` and has a commit. If you add a number,
add its source file too.

## Figures

All figures are drawn in LaTeX (TikZ and pgfplots), so there are no image files. CI refuses images,
and video frames never go into git. `g331_timeline.tex` holds the data for Figure 3. It comes from two
runs of MEVA G331 (180–240 s) at commit `084d6b0`:

- the full pipeline (`python -m serving.pipeline.run`);
- perception with `tracking.stitch.enabled: false`, `tracking.bag_continuity: null` and no
  `min_track_seconds`.

The owner's pieces were matched box for box (IoU > 0.8) between the two runs.

## Build the PDF

- **Overleaf:** upload `main.tex`, `references.bib` and `g331_timeline.tex`, compiler pdfLaTeX.
- **Locally:** `tectonic -X compile main.tex` (macOS: `brew install tectonic`).

The PDF and the LaTeX build files are not committed (`.gitignore` in this folder).
