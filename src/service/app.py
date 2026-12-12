"""Service d'inference FastAPI : sert le modele champion et expose son identite.

Lancement (depuis la racine du projet) :
    uvicorn --app-dir src service.app:app --port 8000

Endpoints (aussi disponibles sous /v1) :
    GET /health      200 si le modele est charge, 503 sinon
    GET /model-info  nom, alias, version, run_id, hash des donnees, quality gate
    POST /predict    {"text": "..."} -> prediction, probabilite, identite du modele
    GET /metrics     compteurs, jauge de chargement, histogramme de latence (Prometheus)
"""

import hashlib
import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
import yaml
from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from text_cleaning import clean_text  # noqa: E402  (meme nettoyage qu'a l'entrainement)

logger = logging.getLogger("uvicorn.error")
DEFAULT_CONFIG = ROOT / "configs" / "service.yaml"
MAX_INPUT_CHARS = 50_000
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)


# ---------------------------------------------------------------------------
# Contrat d'inference (Pydantic strict : champs inconnus, manquants ou invalides -> 422)
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    text: str = Field(min_length=1, max_length=MAX_INPUT_CHARS)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("le texte ne doit pas etre vide")
        return value


class PredictResponse(BaseModel):
    prediction: int
    label: str
    probability: float
    model_name: str
    alias: str
    version: str


class HealthResponse(BaseModel):
    status: str


class ModelInfoResponse(BaseModel):
    model_name: str
    alias: str
    version: str
    source: str
    quality_gate: str
    run_id: str | None = None
    git_commit: str | None = None
    data_train_sha256: str | None = None
    data_test_sha256: str | None = None
    model_sha256: str | None = None
    decision_threshold: float | None = None
    metrics: dict[str, float] | None = None
    reference: bool = False


class ErrorDetail(BaseModel):
    loc: list[str]
    msg: str
    type: str


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[ErrorDetail]
    request_id: str | None = None


class ErrorResponse(BaseModel):
    """Enveloppe d'erreur stable renvoyee par toutes les routes."""

    error: ErrorBody


ERRORS_503 = {503: {"model": ErrorResponse, "description": "Modele non charge"}}
ERRORS_422 = {422: {"model": ErrorResponse, "description": "Requete invalide"}}


class ServiceError(Exception):
    """Erreur metier renvoyee dans l'enveloppe d'erreur stable."""

    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


# ---------------------------------------------------------------------------
# Chargement du modele
# ---------------------------------------------------------------------------
def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path=DEFAULT_CONFIG):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    config["source"] = os.environ.get("MODEL_SOURCE", config["source"])
    return config


def load_local(config):
    """Charge un modele exporte, apres controle de son hash (avant de lire le pickle)."""
    model_path = ROOT / config["local"]["model_path"]
    manifest = json.loads((ROOT / config["local"]["manifest_path"]).read_text())
    expected = manifest.get("model_sha256")
    if expected and expected != sha256_file(model_path):
        raise RuntimeError("model.joblib ne correspond pas au hash du manifeste")
    identity_path = model_path.parent / "release_identity.json"
    if identity_path.exists():  # champion exporte par registry.py export
        info = json.loads(identity_path.read_text())
        identity = {
            "model_name": info["model_name"],
            "alias": info["alias"],
            "version": str(info["version"]),
            "source": "export",
            "quality_gate": info.get("quality_gate") or "inconnu",
        }
    else:  # modele sans identite Registry (ex. modele de reference synthetique)
        identity = {
            "model_name": config["model_name"],
            "alias": "local",
            "version": str(manifest.get("run_id", "unknown"))[:12],
            "source": "local",
            "quality_gate": "non verifie (modele local)",
        }
    return joblib.load(model_path), manifest, identity


def load_from_registry(config):
    """Charge models:/<model_name>@<alias> depuis MLflow Registry."""
    import mlflow

    reg = config["registry"]
    client = mlflow.MlflowClient(tracking_uri=reg["tracking_uri"], registry_uri=reg["tracking_uri"])
    version = client.get_model_version_by_alias(config["model_name"], reg["alias"])
    model_path = mlflow.artifacts.download_artifacts(
        run_id=version.run_id,
        artifact_path="evidence/model.joblib",
        tracking_uri=reg["tracking_uri"],
    )
    manifest_path = mlflow.artifacts.download_artifacts(
        run_id=version.run_id,
        artifact_path="evidence/run_manifest.json",
        tracking_uri=reg["tracking_uri"],
    )
    expected = (version.tags or {}).get("model_sha256")
    if expected and expected != sha256_file(model_path):
        raise RuntimeError("l'artefact telecharge ne correspond pas au hash enregistre")
    manifest = json.loads(Path(manifest_path).read_text())
    identity = {
        "model_name": config["model_name"],
        "alias": reg["alias"],
        "version": str(version.version),
        "source": "registry",
        "quality_gate": (version.tags or {}).get("quality_gate", "inconnu"),
    }
    return joblib.load(model_path), manifest, identity


class ModelState:
    def __init__(self):
        self.model = None
        self.manifest = {}
        self.identity = {}
        self.error = None

    @property
    def loaded(self):
        return self.model is not None

    def load(self, config):
        try:
            loader = load_local if config["source"] == "local" else load_from_registry
            self.model, self.manifest, self.identity = loader(config)
            self.error = None
            logger.info(
                "Modele charge : %s version %s (source %s)",
                self.identity["model_name"], self.identity["version"], self.identity["source"],
            )
        except Exception as exc:  # le service demarre quand meme : /health renverra 503
            self.model, self.error = None, f"{type(exc).__name__}: {exc}"
            logger.error("Chargement du modele impossible (/health renverra 503) : %s", self.error)


# ---------------------------------------------------------------------------
# Metriques Prometheus (format texte, sans dependance supplementaire)
# ---------------------------------------------------------------------------
class Metrics:
    def __init__(self):
        self.requests = {}
        self.bucket_counts = [0] * len(LATENCY_BUCKETS)
        self.latency_sum = 0.0
        self.latency_count = 0

    def count_request(self, endpoint, status):
        key = (endpoint, str(status))
        self.requests[key] = self.requests.get(key, 0) + 1

    def observe_latency(self, seconds):
        self.latency_sum += seconds
        self.latency_count += 1
        for i, bound in enumerate(LATENCY_BUCKETS):
            if seconds <= bound:
                self.bucket_counts[i] += 1

    def render(self, loaded):
        lines = [
            "# HELP spam_api_requests_total Requetes HTTP par endpoint et statut.",
            "# TYPE spam_api_requests_total counter",
        ]
        for (endpoint, status), n in sorted(self.requests.items()):
            lines.append(f'spam_api_requests_total{{endpoint="{endpoint}",status="{status}"}} {n}')
        lines += [
            "# HELP spam_api_model_loaded 1 si le modele est charge.",
            "# TYPE spam_api_model_loaded gauge",
            f"spam_api_model_loaded {1 if loaded else 0}",
            "# HELP spam_api_predict_latency_seconds Latence de /predict.",
            "# TYPE spam_api_predict_latency_seconds histogram",
        ]
        for bound, n in zip(LATENCY_BUCKETS, self.bucket_counts, strict=True):
            lines.append(f'spam_api_predict_latency_seconds_bucket{{le="{bound}"}} {n}')
        lines += [
            f'spam_api_predict_latency_seconds_bucket{{le="+Inf"}} {self.latency_count}',
            f"spam_api_predict_latency_seconds_sum {self.latency_sum}",
            f"spam_api_predict_latency_seconds_count {self.latency_count}",
        ]
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
router = APIRouter()


@router.get("/health", response_model=HealthResponse, responses=ERRORS_503)
def health(request: Request):
    state = request.app.state.model_state
    if not state.loaded:
        raise ServiceError(503, "model_unavailable", state.error or "modele non charge")
    return {"status": "ok"}


@router.get("/model-info", response_model=ModelInfoResponse, responses=ERRORS_503)
def model_info(request: Request):
    state = request.app.state.model_state
    if not state.loaded:
        raise ServiceError(503, "model_unavailable", state.error or "modele non charge")
    m = state.manifest
    return {
        **state.identity,
        "run_id": m.get("run_id"),
        "git_commit": m.get("git_commit"),
        "data_train_sha256": m.get("data_train_sha256"),
        "data_test_sha256": m.get("data_test_sha256"),
        "model_sha256": m.get("model_sha256"),
        "decision_threshold": m.get("decision_threshold"),
        "quality_gate": state.identity["quality_gate"],
        "metrics": m.get("metrics"),
        "reference": bool(m.get("reference", False)),
    }


@router.post(
    "/predict", response_model=PredictResponse, responses={**ERRORS_422, **ERRORS_503}
)
def predict(payload: PredictRequest, request: Request):
    state = request.app.state.model_state
    if not state.loaded:
        raise ServiceError(503, "model_unavailable", state.error or "modele non charge")

    started = time.perf_counter()
    text, nb_urls = clean_text(payload.text)
    if not text:
        raise ServiceError(422, "empty_text", "le texte est vide apres nettoyage")

    frame = pd.DataFrame({"text": [text], "nb_urls": [nb_urls]})
    model = state.model
    positive = list(model.classes_).index(1)
    probability = float(model.predict_proba(frame)[0][positive])
    threshold = state.manifest.get("decision_threshold", 0.5)
    prediction = int(probability >= threshold)

    request.app.state.metrics.observe_latency(time.perf_counter() - started)
    return PredictResponse(
        prediction=prediction,
        label="spam" if prediction == 1 else "ham",
        probability=probability,
        model_name=state.identity["model_name"],
        alias=state.identity["alias"],
        version=state.identity["version"],
    )


@router.get("/metrics", response_class=PlainTextResponse)
def metrics(request: Request):
    return request.app.state.metrics.render(request.app.state.model_state.loaded)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
def error_response(request, status, code, message, details=None):
    body = {
        "error": {
            "code": code,
            "message": message,
            "details": details or [],
            "request_id": getattr(request.state, "request_id", None),
        }
    }
    return JSONResponse(status_code=status, content=body)


def create_app(config=None):
    config = config or load_config()

    @asynccontextmanager
    async def lifespan(app):
        app.state.model_state.load(config)
        yield

    app = FastAPI(title="Spam detection API", version="1.0.0", lifespan=lifespan)
    app.state.model_state = ModelState()
    app.state.metrics = Metrics()

    @app.middleware("http")
    async def request_id_and_metrics(request: Request, call_next):
        request.state.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        route = request.scope.get("route")
        endpoint = route.path if route else "unmatched"
        app.state.metrics.count_request(endpoint, response.status_code)
        return response

    @app.exception_handler(ServiceError)
    async def service_error_handler(request, exc):
        return error_response(request, exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request, exc):
        details = [
            {"loc": [str(p) for p in e["loc"]], "msg": e["msg"], "type": e["type"]}
            for e in exc.errors()
        ]
        return error_response(request, 422, "validation_error", "Requete invalide", details)

    app.include_router(router)
    app.include_router(router, prefix="/v1")
    return app


app = create_app()