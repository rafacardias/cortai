"""Carregamento central da configuracao (config.yaml).

Todos os modulos importam `load_config()` para nao espalhar caminhos/params
pelo codigo. Cache simples para nao reler o YAML a cada chamada.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# Raiz do projeto = pasta que contem config.yaml (um nivel acima de pipeline/)
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Le e cacheia config.yaml. Retorna dict aninhado."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_dir() -> Path:
    """Diretorio raiz dos jobs (absoluto)."""
    cfg = load_config()
    return ROOT / cfg["paths"]["data_dir"]


def job_dir(job_id: str) -> Path:
    """Diretorio de um job especifico: data/jobs/{id}/."""
    return data_dir() / job_id


def db_path() -> Path:
    """Caminho absoluto do SQLite de estado."""
    cfg = load_config()
    return ROOT / cfg["paths"]["db_path"]
