# CMPS 364 progress check-in (Team 1)

The progress update the course asks for: a PDF of **at most two pages**, due Dec 7, for the Dec 8
meeting. It covers goals, data, approach and evaluation plan, progress so far, and problems and plan.
The layout is the course report template's (two columns, 10 pt, Times).

## Fill your part

Open items are red `\todo{...}` marks in `main.tex`. Search for `\todo`, write your text in its place
and delete the `\todo{...}`:

| Who | What |
|---|---|
| Ward | SAM 3 pseudo-labels (clips/frames, status); COCO and fine-tuned mAP on golden A; AWS frames/s; your Dec 8-16 plan |
| Nour | Active-learning status or mAP; your Dec 8-16 plan |
| Rozan | Your Dec 8-16 plan |
| Ahmad | Use of generative AI statement |

The PDF is exactly two pages now, with no room to spare: if you add text, cut as much elsewhere.

## Build the PDF

- **Overleaf:** upload `main.tex`, compiler pdfLaTeX.
- **Locally:** `tectonic -X compile main.tex` (macOS: `brew install tectonic`).

The PDF and LaTeX build files are not committed (`.gitignore` here).
