"""Unit tests for synthetic building data generation."""

import json

import duckdb
import pytest

from data.generate import ASSETS, generate_building_data


@pytest.fixture(scope="module")
def sample_db(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("building_test")
    db_file = tmp_dir / "test_building.duckdb"
    gt_file = tmp_dir / "test_ground_truth.json"

    # Generate 3 days for fast unit test
    generate_building_data(db_path=db_file, ground_truth_path=gt_file, days=3, seed=42)
    return db_file, gt_file


def test_tables_and_asset_counts(sample_db):
    db_file, _ = sample_db
    conn = duckdb.connect(str(db_file))

    tables = [r[0] for r in conn.execute("SHOW TABLES").fetchall()]
    assert set(tables) == {"assets", "telemetry", "alarms", "work_order_history", "audit_log"}

    asset_count = conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
    assert asset_count == len(ASSETS)
    assert asset_count == 12

    conn.close()


def test_alarms_and_ground_truth_consistency(sample_db):
    db_file, gt_file = sample_db
    conn = duckdb.connect(str(db_file))

    alarms = conn.execute("SELECT alarm_id, asset_id, status FROM alarms").fetchall()
    assert len(alarms) == 30

    with gt_file.open("r", encoding="utf-8") as f:
        gt = json.load(f)

    assert len(gt) == 30
    for a_id, _, _ in alarms:
        assert a_id in gt
        assert "expected_root_cause" in gt[a_id]
        assert "is_false_alarm" in gt[a_id]

    conn.close()


def test_telemetry_density(sample_db):
    db_file, _ = sample_db
    conn = duckdb.connect(str(db_file))

    # 3 days = 3 * 24 * 12 = 864 points per metric
    ch1_supply = conn.execute(
        "SELECT COUNT(*) FROM telemetry WHERE asset_id = 'CH-1' AND metric = 'supply_temp'"
    ).fetchone()[0]
    assert ch1_supply == 864

    conn.close()
