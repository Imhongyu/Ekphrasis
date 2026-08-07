# Ekphrasis arXiv source package

This directory is a self-contained arXiv source package for the paper
Can Language Models Imagine Without Seeing? Ekphrasis: Measuring Visual
Creative Ideation in Text-Only LLMs.

## Build locally

Run from this directory:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The package uses PDFLaTeX and includes the bibliography output, ACL style,
bibliography style, and every referenced figure.

## Files to upload

Upload `main.tex`, `main.bbl`, `custom.bib`, `acl.sty`, `acl_natbib.bst`, and
the complete `figures/` directory. The adjacent metadata file is a convenience
for entering the arXiv submission form and is not required by TeX.

## Final checks before submission

1. Confirm the author order, spelling, and email addresses.
2. Select `main.tex` as the top-level TeX file.
3. Use `cs.CL` as the primary category. Add `cs.CV` only if a cross-list is
   desired.
4. Choose the arXiv license in the submission form.
5. Compare the arXiv-generated PDF with the local preview before announcing
   the paper.
