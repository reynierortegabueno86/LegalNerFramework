# LegalNerFramework

Bilingual Named Entity Recognition (NER) research framework for EU legal documents (Spanish / English).

## Features

- Multi-stage NLP pipeline: ingestion, rule-based extraction, embedding discovery, LLM classification, weak supervision, and model training
- Hyperparameter optimization with Optuna
- Bootstrapping and active learning loops
- Entity ontology management with 25+ legal entity types
- Knowledge graph construction
- Evaluation with seqeval, BERTScore, and LLM-as-judge

## Setup

```bash
chmod +x setup.sh
./setup.sh
```

Or manually:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m spacy download es_core_news_lg
python -m spacy download en_core_web_lg
```

## Usage

```bash
source venv/bin/activate

# Full pipeline (Spanish, default)
python main.py

# English documents
python main.py --idioma en --documentos path/to/docs

# Single stage
python main.py --etapa ingesta

# Custom config
python main.py --config path/to/config.yaml
```

### Available stages

`ingesta`, `reglas`, `embeddings`, `llm`, `supervision`, `entrenamiento`, `hpo`, `bootstrapping`, `activo`, `descubrimiento`, `evaluacion`, `grafo`, `todo`

## Project Structure

```
├── annotation/          # LLM labeling and weak supervision
├── bootstrapping/       # Bootstrap loop and active learning
├── config/              # YAML-based configuration
├── data/                # Data storage (raw_documents, output, models, cache)
├── data_pipeline/       # Data loading and preprocessing
├── docs/                # Documentation
├── entity_discovery/    # Pattern matching and embedding clustering
├── evaluation/          # Metrics and evaluation runner
├── knowledge_graph/     # Entity relationship graph
├── ontology/            # Ontology management and expansion
├── training/            # NER trainer, HPO, and monitoring
├── tests/               # Test suite
├── main.py              # Pipeline entry point
├── requirements.txt     # Python dependencies
└── setup.sh             # Environment setup script
```

## Configuration

Edit `config/config.yaml` to customize pipeline parameters. Language-specific settings are nested under `es:` and `en:` keys within each module section.

## License

All rights reserved.
