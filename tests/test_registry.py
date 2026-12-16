"""Tests du registry MLflow (base SQLite temporaire, aucun serveur requis).

Usage :
    pytest tests/test_registry.py -v
"""

import json
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import registry as reg  # noqa: E402

GOOD = {"accuracy": 0.985, "precision": 0.976, "recall": 0.994, "f1": 0.985}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    base = tmp_path_factory.mktemp("registry")
    uri = f"sqlite:///{base / 'mlflow.db'}"
    client = reg.make_client(uri)
    experiment = client.create_experiment("test", artifact_location=str(base / "artifacts"))
    model_dir = base / "model"
    model_dir.mkdir()
    (model_dir / "model.joblib").write_bytes(b"fake model bytes (le registry ne lit que le fichier et son hash)")
    return {"base": base, "uri": uri, "client": client, "experiment": experiment, "model": model_dir}


@pytest.fixture
def policy():
    policy = reg.load_policy()
    policy["model_name"] = f"spam-{uuid.uuid4().hex[:8]}"  # isole chaque test
    return policy


@pytest.fixture
def make_candidate(env):
    """Cree un run MLflow + decision + manifeste, comme train.py et quality_gate.py."""
    counter = {"n": 0}

    def build(metrics=None, decision="ACCEPT"):
        counter["n"] += 1
        metrics = {**GOOD, **(metrics or {})}
        folder = env["base"] / f"cand-{uuid.uuid4().hex[:6]}"
        folder.mkdir()
        model = folder / "model.joblib"
        model.write_bytes((Path(env["model"]) / "model.joblib").read_bytes())

        client = env["client"]
        run = client.create_run(env["experiment"])
        run_id = run.info.run_id
        for key, value in metrics.items():
            client.log_metric(run_id, key, value)
        manifest = {
            "run_id": run_id,
            "model_sha256": reg.sha256_file(model),
            "git_commit": "deadbeef",
            "metrics": metrics,
        }
        (folder / "run_manifest.json").write_text(json.dumps(manifest))
        client.log_artifact(run_id, str(model), "evidence")
        client.log_artifact(run_id, str(folder / "run_manifest.json"), "evidence")
        client.set_terminated(run_id)
        decision_file = folder / "decision.json"
        decision_file.write_text(json.dumps({"decision": decision, "run_id": run_id}))
        return {"folder": folder, "decision": decision_file, "manifest": folder / "run_manifest.json",
                "model": model, "run_id": run_id}

    return build


def register_candidate(env, policy, cand):
    return reg.register(env["client"], policy, cand["decision"], cand["manifest"],
                        cand["model"], cand["folder"] / "registration.json")


def run_select_promote(env, policy, tmp_path):
    selection = tmp_path / "selection.json"
    reg.select(env["client"], policy, selection)
    return reg.promote(env["client"], policy, selection, tmp_path / "promotion.json")


def champion_version(env, policy):
    mv = reg.alias_version(env["client"], policy, "champion")
    return None if mv is None else str(mv.version)


def test_reject_decision_forbids_registration(env, policy, make_candidate):
    cand = make_candidate(decision="REJECT")
    with pytest.raises(reg.RegistryError, match="ACCEPT"):
        register_candidate(env, policy, cand)
    assert env["client"].search_model_versions(f"name='{policy['model_name']}'") == []


def test_same_run_cannot_be_registered_twice(env, policy, make_candidate):
    cand = make_candidate()
    register_candidate(env, policy, cand)
    with pytest.raises(reg.RegistryError, match="deja la version 1"):
        register_candidate(env, policy, cand)
    assert len(env["client"].search_model_versions(f"name='{policy['model_name']}'")) == 1


def test_decision_must_match_manifest_run(env, policy, make_candidate):
    cand = make_candidate()
    cand["decision"].write_text(json.dumps({"decision": "ACCEPT", "run_id": "autre-run"}))
    with pytest.raises(reg.RegistryError, match="ne correspond pas"):
        register_candidate(env, policy, cand)


def test_register_creates_version_with_challenger_alias(env, policy, make_candidate):
    payload = register_candidate(env, policy, make_candidate())
    assert payload["status"] == "REGISTERED" and payload["alias"] == "challenger"
    challenger = reg.alias_version(env["client"], policy, "challenger")
    assert str(challenger.version) == payload["version"]
    assert champion_version(env, policy) is None  # un challenger n'est pas champion


def test_first_eligible_candidate_becomes_champion(env, policy, make_candidate, tmp_path):
    register_candidate(env, policy, make_candidate())
    result = run_select_promote(env, policy, tmp_path)
    assert result["decision"] == "PROMOTE" and champion_version(env, policy) == "1"


def test_better_challenger_moves_only_champion(env, policy, make_candidate, tmp_path):
    register_candidate(env, policy, make_candidate())
    run_select_promote(env, policy, tmp_path)
    register_candidate(env, policy, make_candidate({"f1": 0.99, "precision": 0.99}))
    result = run_select_promote(env, policy, tmp_path)
    assert result["decision"] == "PROMOTE"
    assert champion_version(env, policy) == "2"
    assert len(env["client"].search_model_versions(f"name='{policy['model_name']}'")) == 2


def test_insufficient_gain_keeps_champion(env, policy, make_candidate, tmp_path):
    register_candidate(env, policy, make_candidate())
    run_select_promote(env, policy, tmp_path)
    register_candidate(env, policy, make_candidate({"f1": 0.9855}))  # gain < 0.002
    result = run_select_promote(env, policy, tmp_path)
    assert result["decision"] == "KEEP_CHAMPION"
    assert champion_version(env, policy) == "1"


def test_ineligible_challenger_keeps_champion(env, policy, make_candidate, tmp_path):
    register_candidate(env, policy, make_candidate())
    run_select_promote(env, policy, tmp_path)
    register_candidate(env, policy, make_candidate({"recall": 0.90, "f1": 0.93}))
    selection = reg.select(env["client"], policy, tmp_path / "selection.json")
    assert selection["eligible"] is False and selection["decision"] == "KEEP_CHAMPION"
    assert champion_version(env, policy) == "1"


def test_rollback_moves_alias_without_deleting_versions(env, policy, make_candidate, tmp_path):
    register_candidate(env, policy, make_candidate())
    run_select_promote(env, policy, tmp_path)
    register_candidate(env, policy, make_candidate({"f1": 0.99, "precision": 0.99}))
    run_select_promote(env, policy, tmp_path)
    result = reg.rollback(env["client"], policy, 1, tmp_path / "rollback.json")
    assert result["from_version"] == "2" and result["to_version"] == "1"
    assert champion_version(env, policy) == "1"
    assert len(env["client"].search_model_versions(f"name='{policy['model_name']}'")) == 2


def test_rollback_to_current_champion_is_a_controlled_error(env, policy, make_candidate, tmp_path):
    register_candidate(env, policy, make_candidate())
    run_select_promote(env, policy, tmp_path)
    with pytest.raises(reg.RegistryError, match="deja le champion"):
        reg.rollback(env["client"], policy, 1, tmp_path / "rollback.json")


def test_release_manifest_describes_effective_champion(env, policy, make_candidate, tmp_path):
    cand = make_candidate()
    register_candidate(env, policy, cand)
    run_select_promote(env, policy, tmp_path)
    release = reg.write_release_manifest(env["client"], policy, tmp_path / "release.json", "img:1")
    assert release["version"] == "1" and release["run_id"] == cand["run_id"]
    assert release["quality_gate"] == "ACCEPT" and release["image"] == "img:1"
    assert release["model_sha256"] == reg.sha256_file(cand["model"])


def test_export_champion_copies_verified_files(env, policy, make_candidate, tmp_path):
    cand = make_candidate()
    register_candidate(env, policy, cand)
    run_select_promote(env, policy, tmp_path)
    reg.export_champion(env["client"], policy, tmp_path / "out")
    assert reg.sha256_file(tmp_path / "out" / "model.joblib") == reg.sha256_file(cand["model"])
    identity = json.loads((tmp_path / "out" / "release_identity.json").read_text())
    assert identity["alias"] == "champion" and identity["version"] == "1"
    assert identity["quality_gate"] == "ACCEPT" and identity["run_id"] == cand["run_id"]