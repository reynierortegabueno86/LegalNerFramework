#!/usr/bin/env bash
set -euo pipefail

IDIOMA="${1:-es}"
DOCS="${2:-}"

echo "=========================================="
echo "Legal NER Training Pipeline"
echo "Language: $IDIOMA"
echo "=========================================="

DOCS_ARG=""
if [ -n "$DOCS" ]; then
    DOCS_ARG="--documentos $DOCS"
    echo "Documents: $DOCS"
fi

for etapa in ingesta reglas embeddings llm supervision entrenamiento; do
    echo ""
    echo "------------------------------------------"
    echo "Stage: $etapa"
    echo "------------------------------------------"
    python main.py --idioma "$IDIOMA" --etapa "$etapa" $DOCS_ARG
done

echo ""
echo "=========================================="
echo "Pipeline complete."
echo "=========================================="
