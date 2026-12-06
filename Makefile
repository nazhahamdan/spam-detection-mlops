# Pipeline du projet. Usage : make <cible>
#   make              -> execute tout ce qui est necessaire
#   make validate     -> ingestion + validation
#   make test         -> tests unitaires + scenarios de validation
#   make -B           -> force la re-execution de toutes les etapes

PYTHON ?= uv run --locked python

RAW       = data/raw/enron_spam.csv
VALIDATED = data/validated/enron_spam.csv
TRAIN     = data/processed/train.csv

.PHONY: all install ingest validate preprocess test clean

all: $(TRAIN)

install:
	uv sync --locked

ingest: $(RAW)
validate: $(VALIDATED)
preprocess: $(TRAIN)

# Etape 1 : ingestion (telechargement, une seule fois)
$(RAW): src/ingestion.py
	$(PYTHON) src/ingestion.py

# Etape 2 : validation (si elle echoue, make s'arrete)
$(VALIDATED): $(RAW) src/validation.py
	$(PYTHON) src/validation.py $(RAW)

# Etape 3 : pretraitement (produit aussi data/processed/test.csv)
$(TRAIN): $(VALIDATED) src/preprocessing.py src/text_cleaning.py
	$(PYTHON) src/preprocessing.py $(VALIDATED)

test:
	$(PYTHON) -m pytest tests -v
	$(PYTHON) tests/check_validation.py

# Supprime les sorties recalculables (garde data/raw, long a telecharger)
clean:
	$(PYTHON) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('data/validated', 'data/processed')]"
