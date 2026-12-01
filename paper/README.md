# Building the preprint

From the repository root, install the Python package and its publication extra, then build from the archived ledgers.

```sh
python -m pip install -e '.[paper]'
python scripts/build_paper_artifacts.py
```

The builder checks the benchmark groupings, exact rational tree frontiers, Lean declaration names and certificate digests. It generates the LaTeX macros, vector figures and 300 dpi PNG editions, then validates citations, labels, local links and figure paths. The README's marked data blocks must agree with the ledgers. After an intentional data update, use `python scripts/build_paper_artifacts.py --refresh-readme`.

With a TeX installation the builder compiles in temporary storage and installs the finished PDF only after the checks pass. pdfLaTeX requires BibTeX and the standard packages listed in the manuscript preamble, including `cleveref`, `booktabs` and `microtype`. Tectonic can supply the packages through its bundle. Without an installed engine the builder validates the source and generates both editions of the figures. To compile an existing source bundle directly, run `tectonic paper/main.tex` from the repository root, or `cd paper && latexmk -pdf main.tex`.

Run `python scripts/build_paper_artifacts.py --check` to compare regenerated files byte for byte in the same plotting and TeX environment. A different TeX distribution, font set or PDF engine may produce different PDF bytes. The published author is read from [project metadata](../pyproject.toml), with the local Git user name and then project contributors as fallbacks. The manuscript date comes from the [verification ledger](../results/lean_metrics.json).
