"""Verify all top-level packages are importable."""

import importlib
import pytest

PACKAGES = [
    "annotation",
    "bootstrapping",
    "config",
    "data_pipeline",
    "entity_discovery",
    "evaluation",
    "knowledge_graph",
    "ontology",
    "training",
]


@pytest.mark.parametrize("package", PACKAGES)
def test_import(package):
    importlib.import_module(package)
