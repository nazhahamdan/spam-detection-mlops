"""Tests du quality gate (sans serveur MLflow ni modele : fichiers JSON synthetiques).

Usage :
    pytest tests/test_quality_gate.py -v
"""

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from quality_gate import main  # noqa: E402

GOOD = {"accuracy": 0.985, "precision": 0.976, "recall": 0.994, "f1": 0.985}
MAJORITY = {"accuracy": 0.52, "precision": 0.0, "recall": 0.0, "f1": 0.0}


@pytest.fixture
def workspace(tmp_path):
    """Ecrit un jeu d'entrees valide et renvoie un constructeur d'arguments."""

    def write(name, payload):
        path = tmp_path / name
        path.write_text(json.dumps(payload))
        return path

    policy = yaml.safe_load((ROOT / "configs" / "quality_gate.yaml").read_text())
    config = tmp_path / "policy.yaml"
    config.write_text(yaml.safe_dump(policy))

    files = {
        "metrics": write("metrics.json", GOOD),
        "majority": write("majority.json", MAJORITY),
        "manifest": write(
            "manifest.json",
            {"run_id": "abc", "git_commit": "deadbeef", "git_dirty": False, "metrics": GOOD},
        ),
        "reference": write("reference.json", {"metrics": GOOD}),
        "config": config,
        "output": tmp_path / "out" / "decision.json",
    }

    def args(*extra):
        flat = []
        for key, path in files.items():
            flat += [f"--{key}", str(path)]
        return flat + list(extra)

    return files, args, write


def read_decision(files):
    return json.loads(files["output"].read_text())


def test_nominal_run_is_accepted(workspace):
    files, args, _ = workspace
    assert main(args()) == 0
    assert read_decision(files)["decision"] == "ACCEPT"


def test_low_precision_is_rejected_with_nonzero_exit(workspace):
    files, args, write = workspace
    bad = {**GOOD, "precision": 0.90}
    write("metrics.json", bad)
    write("manifest.json", {"git_dirty": False, "metrics": bad})
    assert main(args()) == 1
    decision = read_decision(files)
    assert decision["decision"] == "REJECT"
    assert any(r.startswith("precision_min") for r in decision["reasons"])


def test_all_rules_are_evaluated_after_first_failure(workspace):
    files, args, write = workspace
    bad = {**GOOD, "precision": 0.90, "recall": 0.90, "f1": 0.90}
    write("metrics.json", bad)
    write("manifest.json", {"git_dirty": False, "metrics": bad})
    main(args())
    decision = read_decision(files)
    failed = {c["name"] for c in decision["checks"] if not c["passed"]}
    assert {"precision_min", "recall_min", "f1_min"} <= failed
    assert len(decision["checks"]) >= 7


def test_decision_json_is_structured(workspace):
    files, args, _ = workspace
    main(args())
    decision = read_decision(files)
    assert {"decision", "run_id", "git_commit", "policy", "checks", "reasons"} <= set(decision)
    for check in decision["checks"]:
        assert {"name", "passed", "observed", "threshold", "rule"} <= set(check)


def test_threshold_override_changes_decision_without_code_change(workspace):
    files, args, _ = workspace
    assert main(args()) == 0
    assert main(args("--set", "min_precision=0.99")) == 1
    assert read_decision(files)["decision"] == "REJECT"


def test_dirty_git_in_manifest_is_rejected(workspace):
    files, args, write = workspace
    write("manifest.json", {"git_dirty": True, "metrics": GOOD})
    assert main(args()) == 1
    names = {c["name"] for c in read_decision(files)["checks"] if not c["passed"]}
    assert "git_clean" in names


def test_manifest_metrics_must_match_metrics_file(workspace):
    files, args, write = workspace
    write("manifest.json", {"git_dirty": False, "metrics": {**GOOD, "f1": 0.5}})
    assert main(args()) == 1
    names = {c["name"] for c in read_decision(files)["checks"] if not c["passed"]}
    assert "manifest_metrics_match" in names


def test_regression_against_reference_is_rejected(workspace):
    files, args, write = workspace
    write("reference.json", {"metrics": {**GOOD, "f1": 0.999}})
    assert main(args()) == 1
    names = {c["name"] for c in read_decision(files)["checks"] if not c["passed"]}
    assert "f1_vs_reference" in names


def test_missing_input_returns_error_code(workspace):
    files, args, _ = workspace
    files["metrics"].unlink()
    assert main(args()) == 2


def test_unknown_override_returns_error_code(workspace):
    _, args, _ = workspace
    assert main(args("--set", "inconnu=1")) == 2