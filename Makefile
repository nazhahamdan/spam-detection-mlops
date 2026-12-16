# Pipeline du projet : make <cible>
#   make                 Exécute tout le pipeline, entraînement compris
#   make validate        Ingère puis valide les données
#   make train           Entraîne le modèle si nécessaire (serveur MLflow requis)
#   make retrain         Force un nouvel entraînement (nouveau run MLflow)
#   make mlflow-server   Lance le serveur MLflow (terminal dédié)
#   make server-check    Vérifie que le serveur MLflow répond
#   make test            Lance les tests et les scénarios de validation
#   make clean           Supprime les sorties recalculables (données, modèle, rapports)
#   make -B              Force la réexécution de toutes les étapes (retélécharge aussi)
#   make gate            Decision sur le modele courant (code de sortie != 0 si REJECT)
#   make gate-scenarios  Rejoue un scenario ACCEPT puis un scenario REJECT (seuil precision 0.99)
#   make register            Enregistre le modele ACCEPT -> alias challenger (serveur MLflow requis)
#   make select              Eligibilite puis classement du challenger vs champion
#   make promote             Applique la decision (PROMOTE / KEEP_CHAMPION) + release_manifest.json
#   make rollback TO=<n>     Reaffecte l'alias champion a la version n (differente du champion)
#   make release             Reecrit reports/release_manifest.json avec l'image $(IMAGE)
#   make api                 Lance l'API en local (sert models:/spam-detection@champion)
#   make openapi             Regenere contracts/openapi.json (a commiter avec toute modif d'API)
#   make bootstrap-reference Modele synthetique de secours (CI) dans release/champion/
#   make docker-build / docker-run / docker-smoke
#   make lint                ruff
#
# train.py refuse de tourner si src/, configs/ ou data/ ont des changements non
# commités. Pour tester quand même : make train TRAIN_ARGS=--allow-dirty

PYTHON     ?= uv run --locked python
TRAIN_ARGS ?=

RAW       = data/raw/enron_spam.csv
VALIDATED = data/validated/enron_spam.csv
TRAIN     = data/processed/train.csv
MODEL     = models/model.joblib
# Autres sorties de train.py, produites en même temps que MODEL
EVIDENCE  = models/run_manifest.json reports/metrics.json reports/confusion_matrix.json reports/baseline_metrics.json reports/class_distribution.json

# Doit correspondre à mlflow.tracking_uri dans configs/train.yaml
MLFLOW_HOST = 127.0.0.1
MLFLOW_PORT = 5000
MLFLOW_URL  = http://$(MLFLOW_HOST):$(MLFLOW_PORT)

# Si une commande échoue, make supprime la cible partiellement écrite
# (sinon un fichier incomplet serait considéré comme à jour au prochain make)
.DELETE_ON_ERROR:

IMAGE       ?= spam-detection-api:dev
CONTAINER   ?= spam-api-smoke
# Port hote different de celui de `make api` (8000) : evite de tester la mauvaise API
DOCKER_PORT ?= 8081

.PHONY: all install ingest validate preprocess train retrain mlflow-server server-check test clean gate gate-scenarios \
	register select promote rollback release api openapi bootstrap-reference lint docker-build docker-run docker-smoke

# Données

all: gate

install:
	uv sync --locked

ingest: $(RAW)

validate: $(VALIDATED)

preprocess: $(TRAIN)

# Étape 1 : ingestion (téléchargement effectué une seule fois)
$(RAW): src/ingestion.py
	$(PYTHON) src/ingestion.py

# Étape 2 : validation (make s'arrête en cas d'échec)
$(VALIDATED): $(RAW) src/validation.py
	$(PYTHON) src/validation.py $(RAW)

# Étape 3 : prétraitement (crée aussi data/processed/test.csv)
$(TRAIN): $(VALIDATED) src/preprocessing.py src/text_cleaning.py
	$(PYTHON) src/preprocessing.py $(VALIDATED)

# Entraînement et suivi MLflow

train: $(MODEL)

# Relance l'entraînement si les données, le code ou la configuration changent
# (produit aussi $(EVIDENCE))
$(MODEL): $(TRAIN) src/train.py configs/train.yaml
	$(PYTHON) src/train.py $(TRAIN_ARGS)

# Entraîne même si le modèle est à jour : -W fait croire à make que train.py
# vient d'être modifié, sans refaire l'ingestion ni le prétraitement
retrain:
	$(MAKE) -W src/train.py $(MODEL)

# Serveur MLflow (à lancer dans un terminal dédié)
mlflow-server:
	$(PYTHON) -m mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host $(MLFLOW_HOST) --port $(MLFLOW_PORT)

# Vérifie que le serveur MLflow répond
server-check:
	$(PYTHON) -c "import urllib.request as u; print(u.urlopen('$(MLFLOW_URL)/health', timeout=3).read().decode())"

# gate est .PHONY : sinon, avec .DELETE_ON_ERROR, un REJECT (code de sortie 1) supprimerait reports/quality_gate_decision.json, qui doit rester lisible pour expliquer le rejet.
gate: $(MODEL)
	$(PYTHON) src/quality_gate.py
 
gate-scenarios: $(MODEL)
	$(PYTHON) src/quality_gate.py --output reports/scenarios/accept/quality_gate_decision.json
	$(PYTHON) src/quality_gate.py --set min_precision=0.99 --output reports/scenarios/reject/quality_gate_decision.json; echo "code de sortie du scenario REJECT : $$?"


# Vérifications (tests/test_train.py est inclus, il n'a pas besoin du serveur MLflow)
test:
	$(PYTHON) -m pytest tests -v
	$(PYTHON) tests/check_validation.py


register:
	$(PYTHON) src/registry.py register
 
select:
	$(PYTHON) src/registry.py select
 
promote:
	$(PYTHON) src/registry.py promote
 
rollback:
	$(PYTHON) src/registry.py rollback --to $(TO)
 
release:
	$(PYTHON) src/registry.py release --image $(IMAGE)
 

api:
	$(PYTHON) -m uvicorn --app-dir src service.app:app --port 8000
 
openapi:
	$(PYTHON) src/service/export_openapi.py
 
bootstrap-reference:
	$(PYTHON) src/bootstrap_reference.py
 
lint:
	$(PYTHON) -m ruff check src tests
 
# Le modele embarque dans l'image est le champion exporte du Registry
release/champion/model.joblib:
	$(PYTHON) src/registry.py export
 
docker-build: release/champion/model.joblib
	docker build --build-arg UV_VERSION=$$(uv --version | cut -d' ' -f2) -t $(IMAGE) .
 
docker-run:
	docker run --rm -p $(DOCKER_PORT):8000 --name $(CONTAINER) $(IMAGE)
 
# Supprime le conteneur meme en cas d'echec du smoke test
docker-smoke:
	-docker rm -f $(CONTAINER) >/dev/null 2>&1
	docker run -d --name $(CONTAINER) -p $(DOCKER_PORT):8000 $(IMAGE)
	$(PYTHON) src/smoke_test.py --url http://127.0.0.1:$(DOCKER_PORT) --wait 60 --expect-source export; status=$$?; docker logs $(CONTAINER) | tail -5; docker rm -f $(CONTAINER) >/dev/null; exit $$status

# Supprime les sorties recalculables : données validées/traitées, modèle, rapports.
# Conserve data/raw (téléchargement long) ainsi que mlflow.db et mlartifacts (historique des runs).
clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('data/validated', 'data/processed')]; [pathlib.Path(p).unlink(missing_ok=True) for p in '$(MODEL) $(EVIDENCE)'.split()]"
