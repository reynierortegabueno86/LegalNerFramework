#!/bin/bash
# Setup del LegalNerFramework
set -e

echo "=== LegalNerFramework - Setup ==="

# Crear entorno virtual si no existe
if [ ! -d "venv" ]; then
    echo "Creando entorno virtual..."
    python3 -m venv venv
fi

echo "Activando entorno virtual..."
source venv/bin/activate

echo "Instalando dependencias..."
pip install --upgrade pip
pip install -r requirements.txt

echo "Descargando modelo spaCy para español..."
python -m spacy download es_core_news_lg

echo "Descargando modelo spaCy para inglés..."
python -m spacy download en_core_web_lg

echo "Creando directorios de datos..."
mkdir -p data/raw_documents data/output data/models data/cache

echo ""
echo "=== Setup completado ==="
echo ""
echo "Para usar el framework:"
echo "  source venv/bin/activate"
echo "  python main.py                                          # Pipeline completo (español)"
echo "  python main.py --idioma en --documentos path/to/docs    # English documents"
echo "  python main.py --etapa ingesta                          # Solo ingesta"
echo "  python main.py --etapa reglas                           # Solo extracción por reglas"
echo ""
echo "Etapas disponibles:"
echo "  ingesta, reglas, embeddings, llm, supervision,"
echo "  entrenamiento, bootstrapping, activo, descubrimiento,"
echo "  evaluacion, grafo, todo"
echo ""
echo "Languages: --idioma es (Spanish, default) | --idioma en (English)"
echo ""
echo "Coloca tus documentos .txt en: data/raw_documents/"
