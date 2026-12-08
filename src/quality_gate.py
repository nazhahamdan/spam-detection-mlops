"""Quality gate : decide ACCEPT ou REJECT a partir des sorties reelles de train.py.

Usage :
    python src/quality_gate.py
    python src/quality_gate.py --set min_precision=0.99      # surcharge un seuil (scenario REJECT)
    python src/quality_gate.py --output reports/scenarios/reject/quality_gate_decision.json

Entrees : reports/metrics.json, reports/baseline_metrics.json (majoritaire),
          models/run_manifest.json, quality_gates/baseline_metrics.json (reference),
          configs/quality_gate.yaml (seuils)
Sortie  : reports/quality_gate_decision.json
Code de sortie : 0 = ACCEPT, 1 = REJECT, 2 = entree manquante ou invalide.
Toutes les regles sont evaluees, meme apres un premier echec.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
EPS = 1e-9
METRIC_NAMES = ("accuracy", "precision", "recall", "f1")
POLICY_KEYS = (
    "min_precision",
    "min_recall",
    "min_f1",
    "max_f1_drop",
    "max_recall_drop",
    "min_accuracy_gain_over_majority",
    "require_clean_git",
)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_check(name, passed, observed, threshold, rule):
    return {
        "name": name,
        "passed": bool(passed),
        "observed": observed,
        "threshold": threshold,
        "rule": rule,
    }


def evaluate_rules(metrics, majority, manifest, reference, policy):
    """Renvoie la liste complete des regles evaluees (aucun arret au premier echec)."""
    ref = reference["metrics"]
    checks = [
        make_check(
            "precision_min",
            metrics["precision"] >= policy["min_precision"] - EPS,
            metrics["precision"],
            policy["min_precision"],
            "precision >= min_precision",
        ),
        make_check(
            "recall_min",
            metrics["recall"] >= policy["min_recall"] - EPS,
            metrics["recall"],
            policy["min_recall"],
            "recall >= min_recall",
        ),
        make_check(
            "f1_min",
            metrics["f1"] >= policy["min_f1"] - EPS,
            metrics["f1"],
            policy["min_f1"],
            "f1 >= min_f1",
        ),
        make_check(
            "f1_vs_reference",
            metrics["f1"] >= ref["f1"] - policy["max_f1_drop"] - EPS,
            metrics["f1"],
            ref["f1"] - policy["max_f1_drop"],
            "f1 >= f1 de reference - max_f1_drop",
        ),
        make_check(
            "recall_vs_reference",
            metrics["recall"] >= ref["recall"] - policy["max_recall_drop"] - EPS,
            metrics["recall"],
            ref["recall"] - policy["max_recall_drop"],
            "recall >= recall de reference - max_recall_drop",
        ),
        make_check(
            "beats_majority_baseline",
            metrics["accuracy"] - majority["accuracy"]
            >= policy["min_accuracy_gain_over_majority"] - EPS,
            metrics["accuracy"] - majority["accuracy"],
            policy["min_accuracy_gain_over_majority"],
            "accuracy - accuracy(toujours ham) >= min_accuracy_gain_over_majority",
        ),
        make_check(
            "manifest_metrics_match",
            all(
                abs(manifest["metrics"][k] - metrics[k]) <= EPS for k in METRIC_NAMES
            ),
            manifest["metrics"],
            metrics,
            "metriques du manifeste identiques a reports/metrics.json",
        ),
    ]
    if policy["require_clean_git"]:
        checks.append(
            make_check(
                "git_clean",
                manifest.get("git_dirty") is False,
                manifest.get("git_dirty"),
                False,
                "manifeste: git_dirty == false",
            )
        )
    return checks


def decide(checks):
    failed = [c for c in checks if not c["passed"]]
    reasons = [
        f"{c['name']} : {c['rule']} (observe {c['observed']}, seuil {c['threshold']})"
        for c in failed
    ]
    return ("REJECT" if failed else "ACCEPT"), reasons


def apply_overrides(policy, overrides):
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep or key not in POLICY_KEYS:
            raise ValueError(f"surcharge invalide '{item}' (cles: {', '.join(POLICY_KEYS)})")
        policy[key] = yaml.safe_load(value)
    return policy


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description="Quality gate ACCEPT / REJECT")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "quality_gate.yaml")
    p.add_argument("--metrics", type=Path, default=ROOT / "reports" / "metrics.json")
    p.add_argument("--majority", type=Path, default=ROOT / "reports" / "baseline_metrics.json")
    p.add_argument("--manifest", type=Path, default=ROOT / "models" / "run_manifest.json")
    p.add_argument(
        "--reference", type=Path, default=ROOT / "quality_gates" / "baseline_metrics.json"
    )
    p.add_argument(
        "--output", type=Path, default=ROOT / "reports" / "quality_gate_decision.json"
    )
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="CLE=VALEUR")
    args = p.parse_args(argv)

    try:
        policy = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        policy = apply_overrides(policy, args.overrides)
        missing = [k for k in POLICY_KEYS if k not in policy]
        if missing:
            raise ValueError(f"seuils absents de la configuration : {missing}")
        metrics = load_json(args.metrics)
        majority = load_json(args.majority)
        manifest = load_json(args.manifest)
        reference = load_json(args.reference)
    except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
        print(f"[ERREUR] entree manquante ou invalide : {exc}", file=sys.stderr)
        return 2

    try:
        checks = evaluate_rules(metrics, majority, manifest, reference, policy)
    except KeyError as exc:
        print(f"[ERREUR] champ manquant dans une entree : {exc}", file=sys.stderr)
        return 2

    decision, reasons = decide(checks)
    write_json(
        args.output,
        {
            "decision": decision,
            "run_id": manifest.get("run_id"),
            "git_commit": manifest.get("git_commit"),
            "policy": policy,
            "checks": checks,
            "reasons": reasons,
        },
    )

    for c in checks:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['name']:<24} {c['rule']}")
    print(f"\nDecision : {decision}  ->  {args.output}")
    for reason in reasons:
        print(f"  - {reason}")
    return 0 if decision == "ACCEPT" else 1


if __name__ == "__main__":
    sys.exit(main())