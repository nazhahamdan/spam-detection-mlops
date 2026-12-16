"""MLflow Registry : enregistrement, selection, promotion et rollback du modele.

Usage (serveur MLflow lance : make mlflow-server) :
    python src/registry.py register              # decision ACCEPT requise -> alias challenger
    python src/registry.py select                # eligibilite puis classement vs champion
    python src/registry.py promote               # applique la decision (PROMOTE / KEEP_CHAMPION)
    python src/registry.py rollback --to 1       # reaffecte l'alias champion (version differente)
    python src/registry.py export                # copie le champion dans release/champion/
    python src/registry.py release --image NOM   # ecrit reports/release_manifest.json

Politique : configs/promotion_policy.yaml. Un candidat REJECT n'est jamais enregistre ;
un challenger eligible n'est pas automatiquement champion ; un rollback ne supprime aucune version.
Code de sortie : 0 ok, 1 refus metier (ex. REJECT), 2 entree manquante ou invalide.
"""

import argparse
import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
METRIC_NAMES = ("accuracy", "precision", "recall", "f1")
EPS = 1e-9


class RegistryError(Exception):
    """Refus metier ou entree invalide (message affiche tel quel)."""


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RegistryError(f"fichier illisible : {path} ({exc})") from exc


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def load_policy(path=ROOT / "configs" / "promotion_policy.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def make_client(uri):
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def alias_version(client, policy, alias_key):
    """Version portee par un alias, ou None si l'alias n'existe pas."""
    try:
        return client.get_model_version_by_alias(
            policy["model_name"], policy["aliases"][alias_key]
        )
    except MlflowException:
        return None


def version_metrics(client, version):
    data = client.get_run(version.run_id).data.metrics
    return {k: float(data[k]) for k in METRIC_NAMES}


# ---------------------------------------------------------------------------
# register : decision ACCEPT obligatoire
# ---------------------------------------------------------------------------
def register(client, policy, decision_path, manifest_path, model_path, out_path):
    decision = read_json(decision_path)
    manifest = read_json(manifest_path)

    if decision.get("decision") != "ACCEPT":
        raise RegistryError("enregistrement refuse : la decision du quality gate n'est pas ACCEPT")
    if decision.get("run_id") != manifest.get("run_id"):
        raise RegistryError("enregistrement refuse : la decision ne correspond pas au run du manifeste")
    if manifest.get("reference"):
        raise RegistryError("enregistrement refuse : modele de reference synthetique")
    if sha256_file(model_path) != manifest.get("model_sha256"):
        raise RegistryError("enregistrement refuse : model.joblib ne correspond pas au manifeste")

    name = policy["model_name"]
    try:
        client.get_registered_model(name)
    except MlflowException:
        client.create_registered_model(name)

    run_id = manifest["run_id"]
    for existing in client.search_model_versions(f"name='{name}'"):
        if existing.run_id == run_id:
            raise RegistryError(
                f"enregistrement refuse : le run {run_id} est deja la version {existing.version}"
            )
    tags = {
        "run_id": run_id,
        "quality_gate": "ACCEPT",
        "git_commit": str(manifest.get("git_commit")),
        "model_sha256": manifest["model_sha256"],
        "data_train_sha256": str(manifest.get("data_train_sha256")),
        "data_test_sha256": str(manifest.get("data_test_sha256")),
    }
    version = client.create_model_version(
        name=name,
        source=f"runs:/{run_id}/evidence/model.joblib",
        run_id=run_id,
        tags=tags,
    )
    client.set_registered_model_alias(name, policy["aliases"]["challenger"], version.version)

    payload = {
        "status": "REGISTERED",
        "model_name": name,
        "version": str(version.version),
        "alias": policy["aliases"]["challenger"],
        **tags,
    }
    write_json(out_path, payload)
    return payload


# ---------------------------------------------------------------------------
# select : eligibilite d'abord, puis classement face au champion
# ---------------------------------------------------------------------------
def check(name, passed, observed, threshold):
    return {"name": name, "passed": bool(passed), "observed": observed, "threshold": threshold}


def select(client, policy, out_path):
    challenger = alias_version(client, policy, "challenger")
    if challenger is None:
        raise RegistryError("aucun challenger : lancez d'abord 'register'")
    champion = alias_version(client, policy, "champion")

    rule = policy["eligibility"]
    metrics = version_metrics(client, challenger)
    checks = [
        check("min_precision", metrics["precision"] >= rule["min_precision"] - EPS,
              metrics["precision"], rule["min_precision"]),
        check("min_recall", metrics["recall"] >= rule["min_recall"] - EPS,
              metrics["recall"], rule["min_recall"]),
        check("min_f1", metrics["f1"] >= rule["min_f1"] - EPS, metrics["f1"], rule["min_f1"]),
    ]
    if rule["require_quality_gate"]:
        gate = (challenger.tags or {}).get("quality_gate")
        checks.append(check("quality_gate_accept", gate == "ACCEPT", gate, "ACCEPT"))
    eligible = all(c["passed"] for c in checks)

    ranking = policy["ranking_metric"]
    reasons, gains, champion_metrics = [], None, None
    if champion is not None:
        champion_metrics = version_metrics(client, champion)
        gains = {
            ranking: metrics[ranking] - champion_metrics[ranking],
            "recall": metrics["recall"] - champion_metrics["recall"],
        }

    if champion is not None and champion.version == challenger.version:
        decision = "KEEP_CHAMPION"
        reasons.append("le challenger est deja le champion")
    elif not eligible:
        decision = "KEEP_CHAMPION"
        reasons += [f"{c['name']} non satisfait" for c in checks if not c["passed"]]
    elif champion is None:
        decision = "PROMOTE"
        reasons.append("aucun champion en place : premier champion")
    else:
        promo = policy["promotion"]
        ok_gain = gains[ranking] >= promo["minimum_f1_gain"] - EPS
        ok_recall = gains["recall"] >= promo["minimum_recall_gain"] - EPS
        if not ok_gain:
            reasons.append(f"gain de {ranking} insuffisant ({gains[ranking]:.4f} < {promo['minimum_f1_gain']})")
        if not ok_recall:
            reasons.append(f"perte de recall excessive ({gains['recall']:.4f} < {promo['minimum_recall_gain']})")
        decision = "PROMOTE" if ok_gain and ok_recall else "KEEP_CHAMPION"
        if decision == "PROMOTE":
            reasons.append("eligible et assez meilleur que le champion")

    payload = {
        "decision": decision,
        "eligible": eligible,
        "ranking_metric": ranking,
        "challenger": {"version": str(challenger.version), "metrics": metrics},
        "champion": None if champion is None else
        {"version": str(champion.version), "metrics": champion_metrics},
        "gains": gains,
        "checks": checks,
        "reasons": reasons,
    }
    write_json(out_path, payload)
    return payload


# ---------------------------------------------------------------------------
# promote / rollback : seul l'alias champion bouge, aucune version n'est supprimee
# ---------------------------------------------------------------------------
def promote(client, policy, selection_path, out_path):
    selection = read_json(selection_path)
    name = policy["model_name"]
    champion_alias = policy["aliases"]["champion"]
    previous = alias_version(client, policy, "champion")

    if selection["decision"] == "PROMOTE":
        new_version = selection["challenger"]["version"]
        client.set_registered_model_alias(name, champion_alias, new_version)
        payload = {
            "decision": "PROMOTE",
            "alias": champion_alias,
            "previous_champion": None if previous is None else str(previous.version),
            "new_champion": new_version,
        }
    else:
        payload = {
            "decision": "KEEP_CHAMPION",
            "alias": champion_alias,
            "champion": None if previous is None else str(previous.version),
            "reasons": selection.get("reasons", []),
        }
    write_json(out_path, payload)
    return payload


def rollback(client, policy, to_version, out_path):
    name = policy["model_name"]
    current = alias_version(client, policy, "champion")
    if current is None:
        raise RegistryError("aucun champion en place : rien a restaurer")
    if str(current.version) == str(to_version):
        raise RegistryError(
            f"rollback invalide : la version {to_version} est deja le champion (erreur controlee)"
        )
    try:
        target = client.get_model_version(name, str(to_version))
    except MlflowException as exc:
        raise RegistryError(f"version {to_version} introuvable") from exc

    client.set_registered_model_alias(name, policy["aliases"]["champion"], target.version)
    payload = {
        "decision": "ROLLBACK",
        "alias": policy["aliases"]["champion"],
        "from_version": str(current.version),
        "to_version": str(target.version),
        "versions_deleted": 0,
    }
    write_json(out_path, payload)
    return payload


# ---------------------------------------------------------------------------
# export / release
# ---------------------------------------------------------------------------
def export_champion(client, policy, dest_dir):
    """Copie le modele et le manifeste du champion dans dest_dir (embarques dans l'image)."""
    import mlflow

    champion = alias_version(client, policy, "champion")
    if champion is None:
        raise RegistryError("aucun champion a exporter")
    uri = client.tracking_uri
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for artifact, target in (
        ("evidence/model.joblib", "model.joblib"),
        ("evidence/run_manifest.json", "run_manifest.json"),
    ):
        local = mlflow.artifacts.download_artifacts(
            run_id=champion.run_id, artifact_path=artifact, tracking_uri=uri
        )
        shutil.copy(local, dest_dir / target)
    expected = (champion.tags or {}).get("model_sha256")
    if expected and expected != sha256_file(dest_dir / "model.joblib"):
        raise RegistryError("l'export ne correspond pas au hash enregistre")
    # Identite du Registry, lue par l'API (et donc par l'image Docker) via /model-info
    write_json(
        dest_dir / "release_identity.json",
        {
            "model_name": policy["model_name"],
            "alias": policy["aliases"]["champion"],
            "version": str(champion.version),
            "run_id": champion.run_id,
            "quality_gate": (champion.tags or {}).get("quality_gate"),
            "model_sha256": expected,
        },
    )
    return {"version": str(champion.version), "dest": str(dest_dir)}


def write_release_manifest(client, policy, out_path, image=None):
    champion = alias_version(client, policy, "champion")
    if champion is None:
        raise RegistryError("aucun champion : pas de release a decrire")
    tags = champion.tags or {}
    payload = {
        "model_name": policy["model_name"],
        "alias": policy["aliases"]["champion"],
        "version": str(champion.version),
        "run_id": champion.run_id,
        "quality_gate": tags.get("quality_gate"),
        "git_commit": tags.get("git_commit"),
        "data_train_sha256": tags.get("data_train_sha256"),
        "data_test_sha256": tags.get("data_test_sha256"),
        "model_sha256": tags.get("model_sha256"),
        "metrics": version_metrics(client, champion),
        "image": image,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    write_json(out_path, payload)
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description="MLflow Registry : register / select / promote")
    parser.add_argument("command", choices=["register", "select", "promote", "rollback", "export", "release"])
    parser.add_argument("--to", type=int, help="version cible du rollback")
    parser.add_argument("--image", help="image Docker a inscrire dans release_manifest.json")
    parser.add_argument("--policy", type=Path, default=ROOT / "configs" / "promotion_policy.yaml")
    args = parser.parse_args(argv)

    try:
        policy = load_policy(args.policy)
        train_config = yaml.safe_load((ROOT / "configs" / "train.yaml").read_text())
        client = make_client(train_config["mlflow"]["tracking_uri"])

        if args.command == "register":
            result = register(client, policy, REPORTS / "quality_gate_decision.json",
                              ROOT / "models" / "run_manifest.json",
                              ROOT / "models" / "model.joblib", REPORTS / "registration.json")
        elif args.command == "select":
            result = select(client, policy, REPORTS / "model_selection.json")
        elif args.command == "promote":
            result = promote(client, policy, REPORTS / "model_selection.json",
                             REPORTS / "promotion_decision.json")
            write_release_manifest(client, policy, REPORTS / "release_manifest.json")
        elif args.command == "rollback":
            if args.to is None:
                raise RegistryError("--to <version> est obligatoire pour le rollback")
            result = rollback(client, policy, args.to, REPORTS / "rollback_decision.json")
            write_release_manifest(client, policy, REPORTS / "release_manifest.json")
        elif args.command == "export":
            result = export_champion(client, policy, ROOT / "release" / "champion")
        else:
            result = write_release_manifest(client, policy, REPORTS / "release_manifest.json", args.image)
    except RegistryError as exc:
        print(f"[REFUS] {exc}", file=sys.stderr)
        return 1
    except (OSError, KeyError, MlflowException) as exc:
        print(f"[ERREUR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())