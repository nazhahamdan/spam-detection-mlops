"""Smoke test HTTP des quatre endpoints (utilise par make docker-smoke et la CI).

Usage :
    python src/smoke_test.py --url http://127.0.0.1:8000 --wait 60 --expect-source export
--expect-source verifie QUI repond (registry = API locale, export = image Docker du champion,
local = modele de reference) : evite de valider par erreur un autre service sur le meme port.
Code de sortie : 0 si tout est conforme, 1 sinon.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def call(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode(), resp.headers
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(), exc.headers


def wait_healthy(base, seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            if call(f"{base}/health")[0] == 200:
                return True
        except OSError:
            pass
        time.sleep(1)
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--wait", type=int, default=30)
    parser.add_argument("--expect-source", choices=["registry", "export", "local"])
    args = parser.parse_args()
    base = args.url.rstrip("/")

    if not wait_healthy(base, args.wait):
        print("[FAIL] /health n'est pas devenu 200 a temps")
        return 1

    failures = []

    status, body, _ = call(f"{base}/model-info")
    info = json.loads(body) if status == 200 else {}
    print(f"Cible : alias={info.get('alias')} version={info.get('version')} "
          f"source={info.get('source')} run_id={info.get('run_id')}")

    def check(name, ok):
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failures.append(name)

    if args.expect_source:
        check(f"source du modele == {args.expect_source}", info.get("source") == args.expect_source)

    for prefix in ("", "/v1"):
        status, body, headers = call(f"{base}{prefix}/health")
        check(f"GET {prefix}/health -> 200 + X-Request-ID", status == 200 and "X-Request-ID" in headers)

        status, body, _ = call(f"{base}{prefix}/model-info")
        info = json.loads(body) if status == 200 else {}
        check(f"GET {prefix}/model-info -> identite complete", status == 200 and all(
            k in info for k in ("model_name", "alias", "version", "run_id")))

        status, body, _ = call(f"{base}{prefix}/predict", {"text": "win free cash prize now click here"})
        result = json.loads(body) if status == 200 else {}
        check(f"POST {prefix}/predict -> prediction valide", status == 200 and result.get("prediction") in (0, 1)
              and 0 <= result.get("probability", -1) <= 1)

    status, body, _ = call(f"{base}/predict", {"text": "bonjour", "extra": 1})
    check("POST /predict avec champ inconnu -> 422", status == 422 and "error" in json.loads(body))

    status, body, _ = call(f"{base}/metrics")
    check("GET /metrics -> compteurs Prometheus", status == 200 and "spam_api_requests_total" in body
          and "spam_api_model_loaded 1" in body)

    print(f"\n{len(failures)} echec(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())