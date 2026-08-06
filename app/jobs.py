"""Estado dos jobs em SQLite + fila de execucao (worker em thread).

Modelo single-user local: uma fila serial simples. A transcricao PODERIA
paralelizar, mas a curadoria via `claude -p` deve ser sequencial (rate limit).
Para manter previsivel, rodamos 1 job por vez de ponta a ponta.

O estado durvel de cada job fica no SQLite; os artefatos (video, transcript,
cuts, clips) vivem no filesystem em data/jobs/{id}/.
"""
from __future__ import annotations

import json
import queue
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from pipeline.config import db_path, job_dir

# Estagios do pipeline (ordem de execucao). "awaiting_curation" e "error"
# sao estados terminais/de-espera fora do fluxo linear.
STATUS_QUEUED = "queued"
STATUS_INGEST = "ingesting"
STATUS_TRANSCRIBE = "transcribing"
STATUS_CURATE = "curating"
STATUS_AWAITING_CURATION = "awaiting_curation"  # fallback manual
STATUS_TRANSLATE = "translating"
STATUS_CAPTION = "captioning"
STATUS_REFRAME = "reframing"
STATUS_RENDER = "rendering"
STATUS_DONE = "done"
STATUS_ERROR = "error"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Cria a tabela de jobs se nao existir."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id           TEXT PRIMARY KEY,
                source_type  TEXT NOT NULL,      -- 'link' | 'upload'
                source       TEXT NOT NULL,      -- url ou nome do arquivo
                title        TEXT,               -- titulo do video (preenchido no ingest)
                status       TEXT NOT NULL,
                progress     TEXT,               -- mensagem humana do passo atual
                options      TEXT NOT NULL,      -- json: preset, num_cuts, nicho, platform
                error        TEXT,
                created_at   TEXT NOT NULL,
                updated_at   TEXT NOT NULL
            )
            """
        )


def create_job(source_type: str, source: str, options: dict[str, Any]) -> str:
    """Insere um job novo e retorna seu id. Cria a pasta do job."""
    job_id = uuid.uuid4().hex[:12]
    job_dir(job_id).mkdir(parents=True, exist_ok=True)
    now = _now()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO jobs (id, source_type, source, title, status, progress, "
            "options, error, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (job_id, source_type, source, None, STATUS_QUEUED, "Na fila",
             json.dumps(options), None, now, now),
        )
    return job_id


def update_job(job_id: str, **fields: Any) -> None:
    """Atualiza campos arbitrarios de um job. `options` vira JSON automaticamente."""
    if not fields:
        return
    if "options" in fields and isinstance(fields["options"], (dict, list)):
        fields["options"] = json.dumps(fields["options"])
    fields["updated_at"] = _now()
    cols = ", ".join(f"{k} = ?" for k in fields)
    with _connect() as conn:
        conn.execute(f"UPDATE jobs SET {cols} WHERE id = ?",
                     (*fields.values(), job_id))


def set_status(job_id: str, status: str, progress: str = "") -> None:
    """Atalho para atualizar status + mensagem de progresso."""
    update_job(job_id, status=status, progress=progress)


def set_error(job_id: str, message: str) -> None:
    update_job(job_id, status=STATUS_ERROR, error=message, progress="Falhou")


def get_job(job_id: str) -> Optional[dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if not row:
        return None
    job = dict(row)
    job["options"] = json.loads(job["options"]) if job["options"] else {}
    return job


def list_jobs(limit: int = 100) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for row in rows:
        job = dict(row)
        job["options"] = json.loads(job["options"]) if job["options"] else {}
        out.append(job)
    return out


# ----------------------------------------------------------------------------
# Fila de execucao: worker unico em thread. Um `dispatch` (roteador de tarefas)
# e injetado para evitar import circular com o pipeline. A fila carrega TASK
# DICTS: {"type": "job"|"edit", "job_id": ..., ...} — assim o mesmo worker serial
# processa tanto jobs inteiros quanto edicoes de 1 clipe (re-render sob demanda).
# ----------------------------------------------------------------------------
_work_queue: "queue.Queue[dict]" = queue.Queue()
_worker_started = False
_worker_lock = threading.Lock()


def start_worker(dispatch: Callable[[dict], None]) -> None:
    """Inicia o worker em background (idempotente). `dispatch(task)` roteia a task."""
    global _worker_started
    with _worker_lock:
        if _worker_started:
            return
        _worker_started = True

        def _loop() -> None:
            while True:
                task = _work_queue.get()
                try:
                    dispatch(task)
                except Exception as exc:  # noqa: BLE001 — worker nunca deve morrer
                    # So um job inteiro vira 'error'; edicao de clipe e best-effort
                    # (o proprio run_edit registra o erro no clipe).
                    if task.get("type") == "job" and task.get("job_id"):
                        set_error(task["job_id"], f"{type(exc).__name__}: {exc}")
                    else:
                        print(f"[worker] task {task} falhou: {exc}")
                finally:
                    _work_queue.task_done()

        threading.Thread(target=_loop, daemon=True, name="cortai-worker").start()


def enqueue(job_id: str) -> None:
    """Coloca um job inteiro na fila de processamento."""
    _work_queue.put({"type": "job", "job_id": job_id})


def enqueue_task(task: dict) -> None:
    """Coloca uma task arbitraria (ex.: edicao de clipe) na fila."""
    _work_queue.put(task)
