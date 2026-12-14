"""Repository-level consistency: layout, documentation and quoted headline numbers."""
from __future__ import annotations

from pathlib import Path

import pytest

from conftest import ROOT


def test_repository_layout_exists():
    for relative in [
        "README.md", "requirements.txt", "data/splits", "src/clustering",
        "src/prediction", "src/evaluation", "src/modelling",
        "outputs/clustering", "outputs/mlp", "outputs/modelling",
        "notebooks", "scripts", "docs", "docs/reports", "tests",
    ]:
        assert (ROOT / relative).exists(), relative


def test_legacy_notebooks_are_isolated_from_the_current_pipeline():
    legacy = ROOT / "notebooks" / "legacy_synthetic_data"
    assert legacy.is_dir()
    assert (legacy / "README.md").exists()
    for name in ("01_data_preprocessing.ipynb", "02_clustering.ipynb", "03_baseline_models.ipynb"):
        assert (legacy / name).exists(), name
        assert not (ROOT / name).exists(), f"{name} should not sit at the repository root"


def test_documentation_covers_the_report_requirements():
    for relative in [
        "docs/DATA_DICTIONARY.md",
        "docs/Dataset_Provenance.md",
        "scripts/00_clean_raw.py",
        "scripts/01_build_real_data.py",
        "docs/MEMBER_C_METHODS.md",
        "docs/REPRODUCIBILITY.md",
        "docs/reports/Third_Progress_Report.pdf",
        "docs/reports/Member_C_Third_Project_Report.pdf",
    ]:
        assert (ROOT / relative).stat().st_size > 0, relative


def test_readme_quotes_the_same_headline_numbers_as_the_artefacts():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for value in ("0.4432", "90.95", "60.67", "0.704", "0.735", "0.7207"):
        assert value in text, value


def test_readme_documents_the_run_commands():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for command in (
        "python -m src.clustering.run_clustering",
        "python -m src.prediction.mlp",
        "pytest -q",
    ):
        assert command in text, command


def test_requirements_cover_every_imported_third_party_package():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for package in ("numpy", "pandas", "scikit-learn", "matplotlib", "seaborn",
                    "joblib", "scipy", "imbalanced-learn", "torch", "pytest"):
        assert package in requirements, package
