"""Shared pytest fixtures."""

import shutil
from pathlib import Path

import pytest

from data.generate import generate_building_data


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    """Provide a seeded test database path."""
    prod_db = Path(__file__).resolve().parents[1] / "data" / "building.duckdb"
    if prod_db.exists():
        tmp_dir = tmp_path_factory.mktemp("test_db_dir")
        test_db = tmp_dir / "test_building.duckdb"
        shutil.copy(prod_db, test_db)
        return test_db

    tmp_dir = tmp_path_factory.mktemp("test_db_dir")
    test_db = tmp_dir / "test_building.duckdb"
    gt_file = tmp_dir / "test_ground_truth.json"
    generate_building_data(db_path=test_db, ground_truth_path=gt_file, days=3, seed=42)
    return test_db
