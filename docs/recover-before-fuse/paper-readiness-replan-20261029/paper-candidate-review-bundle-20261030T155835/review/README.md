# Recover Before Fuse: current review candidate

This is a review draft, not a submission-ready paper. The main document has 7 pages; the current supplement has 5 pages. Existing PDFs are unchanged copies of the previously compiled and visually reviewed versions. This packaging step does not rerun experiments or create new numerical acceptance.

## Contents and compilation

`latex/` contains all TeX, bibliography, local template styles and the embedded vector figure required by these two documents. From that directory, compile with TeX Live, latexmk and BibTeX:

```
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build supplement.tex
```

`pdf/` contains the reviewed outputs. `evidence/` records the original source and rendered QA chain. The CVPR 2017 template is a layout choice, not a claim of submission to that conference. Original thesis files and previous candidates are preserved. This package does not publish any source or data externally.

## Scientific scope

SPD evaluates car on the already-seen validation split and remains exploratory. V2V4Real evaluates the official merged vehicle class on official test; known train/test overlap must be disclosed. Test does not select configurations. The fixed0002 figure is a negative diagnostic: a historical-support difference with byte-identical current outputs. It does not show physical occlusion, causal benefit or improved tracking. Finite checks and partial teachers do not establish a complete method.

Complete teachers, learned-priority training and replays, all required dataset/seed comparisons, restricted-support ablations, original-protocol native baselines, isolated same-resource repeats and final independent statistics remain necessary. Missing or pending rows are not zeros or measured negative results. Historical M3 seed2027 strict replay failure is retained as descriptive evidence, not qualified inference.

## Provenance boundary

MANIFEST.json binds every packaged member to its SHA256 and each copied member to its source. Evidence files retain external source references; the package is self-contained for compilation, not a copy of the full raw experiment corpus. Rendering QA happened at the times recorded in those receipts; packaging time is not a new rendering or scientific verification time. No live task was stopped or restarted.
