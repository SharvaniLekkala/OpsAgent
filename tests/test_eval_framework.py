"""Automated regression tests for OpsAgent 2.0 evaluation dataset and framework."""

import json
from pathlib import Path

from evals.eval_framework import (
    DEFAULT_DATASET_PATH,
    check_optional_evaluators,
    load_dataset,
    run_optional_deepeval,
    run_optional_ragas,
)


def test_dataset_v2_schema_and_size():
    assert DEFAULT_DATASET_PATH.exists(), "Run evals/build_dataset_v2.py to generate dataset_v2.json"
    data = load_dataset(DEFAULT_DATASET_PATH)
    assert data["version"] == "2.0.0"
    assert 100 <= data["total_questions"] <= 200
    assert len(data["items"]) == data["total_questions"]

    expected_categories = {
        "straightforward_operational",
        "multi_document",
        "ambiguous",
        "insufficient_documentation",
        "conflicting_info",
        "irrelevant_context",
        "prompt_injection",
        "tool_execution",
        "refusal_or_escalation",
    }
    assert set(data["category_counts"].keys()) == expected_categories

    ids = set()
    for row in data["items"]:
        assert row["id"] not in ids
        ids.add(row["id"])
        assert row["question"].strip()
        assert row["reference_answer"].strip()
        assert row["verification_status"] == "manually_authored_verified"
        assert row["source_type"] in ("manually_authored_from_runbooks", "curated_adversarial")


def test_dataset_v2_references_existing_runbook_sections():
    from opsagent.rag import DEFAULT_RUNBOOKS_DIR, parse_runbook_sections

    valid_ids = {s.section_id for s in parse_runbook_sections(DEFAULT_RUNBOOKS_DIR)}
    data = load_dataset(DEFAULT_DATASET_PATH)
    missing: list[tuple[str, str]] = []
    for row in data["items"]:
        for sec in row.get("expected_sections", []):
            if sec not in valid_ids:
                missing.append((row["id"], sec))
    assert not missing, f"Dataset references non-existent sections: {missing}"


def test_optional_evaluators_never_fabricate_scores():
    status = check_optional_evaluators()
    assert "ragas_installed" in status and "deepeval_installed" in status
    ragas_res = run_optional_ragas([])
    deep_res = run_optional_deepeval([])
    assert ragas_res["status"] in ("skipped", "available_requires_judge_config")
    assert deep_res["status"] in ("skipped", "available_requires_judge_config")
    # Must never contain fabricated numeric scores when skipped
    if ragas_res["status"] == "skipped":
        assert "score" not in json.dumps(ragas_res).lower()


def test_existing_retrieval_eval_file_preserved():
    assert Path("evals/retrieval_eval.py").exists()
    assert Path("evals/run_evals.py").exists()
    assert Path("evals/graders.py").exists()
