# Reporting

`deconvolve report <run_dir>` compiles one run directory into a PDF dossier at
`<run_dir>/report.pdf` — configuration, timings, the metric tables, and
every figure, in one document. `--force` recompiles an up-to-date PDF;
`--no-compile` stops at `artifacts/report.tex` so the LaTeX can be inspected
without a TeX installation.

**The run directory has two files at the top and everything else under
`artifacts/`.** `config.json` and `report.pdf` are what a human opens; the
weights, histories, metric JSON and component figures are inputs to the
report, and burying them is what made the directory readable at a glance.
`artifacts_dir(run_dir)` is the single accessor and it creates the directory,
so anything that only _reads_ must use `run_dir / ARTIFACTS_DIR` instead —
rendering a report must not mkdir into a directory it was handed.

**`report` is the only command needed after a baseline.** `workflows/report.py`
redraws the figures if their inputs changed, then `build_report` recompiles if
the PDF's did. `artifacts/inputs.json` (`reporting/inputs.py`) holds one SHA-256
per input for each of the two:

- figures: `config.json`, `generator.keras`, `history.npz`, `observables.json`
  and whichever `*_weights.npz` exist. Written by `draw_figures`, so `train`, `plot` and
  `report` all keep it current.
- `report.pdf`: the rendered LaTeX, which already contains every metric, timing
  and template change, plus the figure PDFs. The absolute figure path is
  stripped before hashing, or moving a run would make it stale.

Hashes, not mtimes: copying a run off the cluster resets mtimes. Not covered:
the plotting code, so rerun `deconvolve plot` after restyling a figure.
`report` refuses to redraw a jet run whose caches are missing, since that would
start the Zenodo download, and `--no-compile` never redraws.

Figures use LaTeX if it is installed (`plotting.uses_latex`) and STIX fonts with
plain method names if not. Matplotlib reads part of the style when it renders, so
a figure must be rendered under the style it was drawn in; `api/plots.py`
remembers which that was. Turning a LaTeX figure into a PNG also takes `dvipng`.

`src/deconvolve/reporting/templates/report.tex` is the document; `src/deconvolve/reporting/report.py` only fills
in `<<TOKEN>>` slots and never decides layout. All rounding policy lives in
the template's `siunitx` column types, so changing how a number reads is a
LaTeX edit, not a Python one.

Two things about the figures are load-bearing:

**Jet observables are presented in physics order, not storage order.**
`JET_DISPLAY_ORDER` and `JET_VARIABLE_GROUPS` in `coretypes/constants.py` give
the twelve observables as four physics groups (mass and hard scale;
continuous angularities; splitting and 2-prong substructure; hadronization,
multiplicity and fragmentation), and `display_order()` maps a run's variables
onto it. This is presentation only — `SUBSTRUCTURE_VARIABLES` remains the
canonical storage order and the cache key, and must not be reordered (see
[data-model.md](data-model.md)).

**The level figures are paginated, and the report has to agree.**
`figure_pages(dim)` is the page count for both, six panels to a page;
`report.py` emits that many `\includegraphics[page=k]` blocks without opening
the file. A run whose figures were drawn before pagination has a one-page PDF
and `pdflatex` fails with "required page does not exist". `deconvolve report`
redraws such a run first, because it has no `inputs.json`.

The figure pages are landscape with their own `\newgeometry{margin=8mm}`,
and two independent knobs set how they read. A panel's width on the page is
`linewidth / PANEL_COLUMNS` whatever the figure's inch size, because
`\includegraphics[width=\linewidth]` scales the figure by exactly as much as
widening it grew the figure. What the inches DO set is the rendered text size,
`font.size * linewidth_pt / (72 * figure_width_in)`. So `PANEL_COLUMNS` sizes
the panels and `PANEL_WIDTH_INCHES` sizes their labels, downwards.

That holds only for a page with all `PANEL_COLUMNS` columns. A figure with fewer
(a 1D or 2D Gaussian run) is narrower in inches but scaled to the same full
width, and a single panel is nearly square: at 749.4pt wide it stood ~730pt
tall against a 568.8pt text height, overflowed, and pushed itself onto the next
page, leaving a blank one before it. `\ReportPage` therefore also caps the
height (`height=0.95\textheight,keepaspectratio`); a full-width multi-column
page never reaches the cap, so the jet figures are unchanged.

The portrait pages flow rather than breaking per section: config and timing on
the first, `\clearpage`, then both metric levels, which share a page for a few
observables. What keeps that from stranding a heading at the foot of a page is
the `\nopagebreak` after every `\ReportSection`, `\FigureLabel` and section
blurb. The sliced-Wasserstein note starts with `\leavevmode` before `\color`
for the same reason: `\color` in vertical mode inserts a whatsit, which is a
legal break point the `\nopagebreak` before it does not cover, and the note
spilled alone onto an otherwise empty page. The metric tables run at
`\arraystretch` 1.0 (`\MetricRows`) rather than 1.10; that 10% is what lets
two observables' worth of both levels fit on one page.

Figure defects do not fail tests. Clipped labels, missing titles, overlapping
text, an occluded inset and a wrong panel aspect all passed a green suite here
and were caught only by rendering the PDF and measuring artist bounding boxes.
Render and look before claiming a plotting change works.
