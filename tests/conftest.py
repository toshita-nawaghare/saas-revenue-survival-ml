"""Pytest configuration and shared synthetic dataset fixture."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from saas_analytics.data_generator import generate_saas_datasets


@pytest.fixture(scope="session")
def sample_raw_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    raw_dir = tmp_path_factory.mktemp("saas_raw")
    generate_saas_datasets(output_dir=raw_dir, n_customers=240, max_months=18, seed=7)
    return raw_dir
