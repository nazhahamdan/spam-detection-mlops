"""Exporte le contrat OpenAPI de l'API dans contracts/openapi.json (make openapi)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from service.app import create_app, load_config  # noqa: E402

CONTRACT = ROOT / "contracts" / "openapi.json"


def build_contract():
    return create_app(load_config()).openapi()


if __name__ == "__main__":
    CONTRACT.parent.mkdir(parents=True, exist_ok=True)
    CONTRACT.write_text(json.dumps(build_contract(), indent=2, sort_keys=True) + "\n")
    print(f"Contrat ecrit dans {CONTRACT}")