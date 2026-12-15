# Final project report (two pages)

`Final_Project_Report.pdf` is the submitted report: **A4, exactly two pages**, containing the five
required items (overview and problem, models and complete pipeline, results with figures and the
repository link, difficulties and responses, and what we learned).

## Files

| File | Purpose |
|---|---|
| `Final_Project_Report.pdf` | the submission itself |
| `report.html` | the source of the PDF (HTML + print CSS) |
| `make_figs.py` | rebuilds the four figures from `outputs/`, so no number in the report is typed by hand |
| `fig_pipeline.png` | Figure 1 — end-to-end pipeline |
| `fig_ablation.png` | Figure 2 — five-way MLP ablation (test ROC-AUC) |
| `fig_clusters.png` | Figure 3 — segment sizes and repurchase rates |
| `fig_roc.png` | Figure 4 — test ROC for three MLP ablations |

## Rebuilding

```bash
python docs/reports/final/make_figs.py       # figures, read from outputs/
```

Then print the HTML to PDF with a Chromium browser (no extra Python dependency):

```bash
chrome --headless=new --disable-gpu --no-pdf-header-footer \
       --print-to-pdf=Final_Project_Report.pdf report.html
```

Every figure number is read from `outputs/`; every number in the text is asserted by
`tests/test_final_report.py`, which also checks the page count and the repository URL. If a model
output changes, the test suite fails before the report can quietly disagree with it.
