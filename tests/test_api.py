"""Tests de l'API FastAPI (modele de reference synthetique, sans MLflow ni donnees).

Usage :
    pytest tests/test_api.py -v
Le contrat contracts/openapi.json doit etre a jour : make openapi
"""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bootstrap_reference import build_reference  # noqa: E402
from service.app import create_app, load_config  # noqa: E402
from service.export_openapi import CONTRACT, build_contract  # noqa: E402


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    return build_reference(tmp_path_factory.mktemp("champion"), force=True)


def local_config(model_dir):
    config = load_config()
    config["source"] = "local"
    config["local"] = {
        "model_path": str(Path(model_dir) / "model.joblib"),
        "manifest_path": str(Path(model_dir) / "run_manifest.json"),
    }
    return config


@pytest.fixture
def client(model_dir):
    with TestClient(create_app(local_config(model_dir))) as c:
        yield c


SPAM = {"text": "win free cash prize now click here http://x.example.com/a"}
HAM = {"text": "meeting agenda for the project review tomorrow"}


@pytest.mark.parametrize("prefix", ["", "/v1"])
def test_health_ok_when_model_loaded(client, prefix):
    response = client.get(f"{prefix}/health")
    assert response.status_code == 200
    assert "X-Request-ID" in response.headers


def test_health_503_when_model_missing(tmp_path):
    config = local_config(tmp_path)  # dossier vide : aucun modele
    with TestClient(create_app(config)) as c:
        assert c.get("/health").status_code == 503
        assert c.get("/health").json()["error"]["code"] == "model_unavailable"
        assert c.post("/predict", json=SPAM).status_code == 503


def test_load_failure_is_logged(tmp_path, caplog):
    with caplog.at_level("ERROR", logger="uvicorn.error"), TestClient(
        create_app(local_config(tmp_path))
    ):
        pass
    assert any("Chargement du modele impossible" in r.message for r in caplog.records)


def test_model_info_exposes_identity(client):
    info = client.get("/model-info").json()
    for key in ("model_name", "alias", "version", "run_id", "model_sha256", "quality_gate"):
        assert key in info
    assert info["reference"] is True


def test_exported_champion_identity_is_exposed(model_dir, tmp_path):
    export = tmp_path / "export"
    export.mkdir()
    for name in ("model.joblib", "run_manifest.json"):
        (export / name).write_bytes((Path(model_dir) / name).read_bytes())
    (export / "release_identity.json").write_text(json.dumps(
        {"model_name": "spam-detection", "alias": "champion", "version": "7", "quality_gate": "ACCEPT"}
    ))
    with TestClient(create_app(local_config(export))) as c:
        info = c.get("/model-info").json()
        assert (info["alias"], info["version"], info["quality_gate"]) == ("champion", "7", "ACCEPT")
        assert c.post("/predict", json=SPAM).json()["version"] == "7"


def test_predict_returns_prediction_and_identity(client):
    body = client.post("/predict", json=SPAM).json()
    assert body["prediction"] in (0, 1)
    assert body["label"] in ("spam", "ham")
    assert 0.0 <= body["probability"] <= 1.0
    assert {"model_name", "alias", "version"} <= set(body)


def test_predict_separates_obvious_spam_and_ham(client):
    assert client.post("/predict", json=SPAM).json()["prediction"] == 1
    assert client.post("/predict", json=HAM).json()["prediction"] == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"text": "bonjour", "extra": 1},   # champ inconnu
        {},                                 # champ manquant
        {"text": 123},                      # type invalide (strict)
        {"text": ""},                       # vide
        {"text": "   "},                    # espaces seulement
    ],
)
def test_invalid_payload_is_422_with_stable_envelope(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    error = response.json()["error"]
    assert {"code", "message", "details", "request_id"} <= set(error)


def test_request_id_is_echoed(client):
    response = client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert response.headers["X-Request-ID"] == "abc-123"


def test_metrics_exposes_prometheus_series(client):
    client.post("/predict", json=SPAM)
    text = client.get("/metrics").text
    assert 'spam_api_requests_total{endpoint="/predict",status="200"}' in text
    assert "spam_api_model_loaded 1" in text
    assert "spam_api_predict_latency_seconds_count 1" in text


def test_tampered_model_is_refused(model_dir, tmp_path):
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "run_manifest.json").write_text((Path(model_dir) / "run_manifest.json").read_text())
    (copy / "model.joblib").write_bytes(b"not the model")
    with TestClient(create_app(local_config(copy))) as c:
        assert c.get("/health").status_code == 503
        assert "hash" in c.get("/health").json()["error"]["message"]


def test_openapi_contract_is_up_to_date():
    assert CONTRACT.exists(), "contrat absent : lancez 'make openapi'"
    committed = json.loads(CONTRACT.read_text())
    assert committed == json.loads(json.dumps(build_contract(), sort_keys=True)), (
        "l'API a change : regenerez le contrat avec 'make openapi'"
    )