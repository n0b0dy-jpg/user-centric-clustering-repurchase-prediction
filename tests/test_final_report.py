"""The submitted two-page report must agree with the committed artefacts.

These checks are deliberately shallow but load-bearing: they pin the page limit,
the repository link and every headline number the report quotes, so a regenerated
result cannot leave the PDF silently out of date.
"""
from __future__ import annotations

import re

import pytest
from pypdf import PdfReader

from conftest import MLP, ROOT

FINAL = ROOT / "docs" / "reports" / "final"
PDF = FINAL / "Final_Project_Report.pdf"


@pytest.fixture(scope="module")
def report_text() -> str:
    text = "\n".join(page.extract_text() or "" for page in PdfReader(PDF).pages)
    return text


def test_the_submission_is_two_pages_at_most():
    assert PDF.stat().st_size > 50_000
    assert len(PdfReader(PDF).pages) == 2


def test_repository_link_is_printed_in_the_report(report_text):
    squashed = re.sub(r"\s+", "", report_text)
    assert "github.com/n0b0dy-jpg/user-centric-clustering-repurchase-prediction" in squashed


def test_the_five_required_items_have_headings(report_text):
    for heading in ("OVERVIEW AND PROBLEM", "MODELS", "FINAL RESULTS",
                    "DIFFICULTIES AND HOW WE ADDRESSED THEM", "WHAT WE LEARNED"):
        assert heading in report_text, heading


def test_report_quotes_the_committed_headline_numbers(report_text):
    for value in ("805,549", "2,718", "1,902", "0.4432", "90.95", "60.67",
                  "0.735", "0.879", "0.7207", "0.6706", "0.7700", "0.8309"):
        assert value in report_text, value


def test_report_numbers_trace_back_to_the_artefacts(report_text):
    import pandas as pd

    table = pd.read_csv(MLP / "ablation_results.csv").set_index("experiment")
    for experiment, row in table.iterrows():
        assert f"{row['test_roc_auc']:.3f}" in report_text, f"AUC of {experiment}"


def test_all_figures_used_by_the_report_exist():
    html = (FINAL / "report.html").read_text(encoding="utf-8")
    for name in re.findall(r'src="(fig_[^"]+)"', html):
        assert (FINAL / name).stat().st_size > 10_000, name
