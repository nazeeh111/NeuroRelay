# Manuscript source

The [compiled PDF](main.pdf) is an unbranded research manuscript.
[The source archive](source.tar.gz) includes the root document, abstract,
inline bibliography, generated table macros and four vector figures.
It contains no model weights or recordings.

The PDF is built from the extracted archive with PDFLaTeX. In a fresh
checkout use the following commands from the repository root.

```sh
python paper/bundle.py --check
mkdir -p runs/tex
tar -xzf paper/source.tar.gz -C runs/tex
cd runs/tex
export SOURCE_DATE_EPOCH=1797638400 FORCE_SOURCE_DATE=1
for pass in 1 2 3; do
    pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
done
pdffonts main.pdf
pdftoppm -scale-to 1100 -png main.pdf inspection
```

Standard TeX Live packages suffice. No shell escape, BibTeX, external
font installation, Python rendering or network fetch is required by the
manuscript. The project also checks compilation with Tectonic. Font
metrics and PDF bytes can differ across engines. The submitted bundle
uses `main.tex` at its root and relative figure paths.

Run `python -m study.tables` and `python -m study.figures` from the
repository root to regenerate derived panels from the archived results.
Run `python paper/bundle.py` to refresh the deterministic source archive.
Verify the new file with `--check` and inspect every page after rebuilding.

No author, affiliation or funding information was supplied. The document
omits these fields so a submitting author can add verified byline and
disclosure details. The package has not been uploaded to arXiv. Check
[arXiv's source requirements](https://info.arxiv.org/help/submit_tex.html)
when preparing a submission.

## Build and visual inspection

[Build 50557228436](https://github.com/nazeeh111/NeuroRelay/actions/runs/50557228436)
checked the source archive, extracted it to an empty directory and ran
three passes of pdfTeX 1.40.25 from TeX Live 2023 on Linux. Its log passed
the checks for missing characters, overfull boxes, broken references and
citation warnings. All fonts were embedded and no Type 3 fonts were used.
A second offline build with Tectonic also produced 24 pages.

All 24 pages of the distributed PDF were rendered and inspected. Pages
1–6 cover the abstract, data, native scoring and equations. Pages 7–13
cover comparisons, drift and fault figures, service and recovery. Pages
14–21 cover the separate archive, uncertainty, repeated training and
feedback experiments. Pages 22–24 cover the invoice, limitations and
references. No clipping, missing symbols or overlapping table entries
were found.

- Source SHA-256 `0909be1979ea97cd48f61d4d5e57438a9dcb7df352a2dc59ce57d2a3a9aaf46d`
- PDF SHA-256 `e9a3aa651e5b5213bd1ddb641ddfe5663dc412bda4a048236f98c10cd0d26107`
