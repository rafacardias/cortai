"""Web UI local (FastAPI) — upload/link, fila, preview, nota e download.

Sobe tudo em 1 processo: `uvicorn app.main:app`. O worker roda em thread
(1 job por vez, serial — respeita rate limit do cerebro).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from app import jobs
from pipeline import render, runner
from pipeline.config import ROOT, job_dir

# Campos de override de legenda aceitos pela edicao (o resto e ignorado)
_CAPTION_OVERRIDE_KEYS = {"highlight_color", "primary_color", "font_scale", "margin_v"}

app = FastAPI(title="cortai")
STATIC = Path(__file__).parent / "static"


@app.on_event("startup")
def _startup() -> None:
    jobs.init_db()
    jobs.start_worker(runner.dispatch)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.post("/api/jobs")
async def create_job(
    source_type: str = Form(...),
    link: str = Form(""),
    preset: str = Form("word_pop"),
    nicho: str = Form("default"),
    num_cuts: int = Form(3),
    source_lang: str = Form("auto"),
    output_lang: str = Form("original"),
    montage: bool = Form(True),
    file: UploadFile | None = File(None),
) -> JSONResponse:
    options = {"preset": preset, "nicho": nicho, "num_cuts": num_cuts,
               "source_lang": source_lang, "output_lang": output_lang,
               "montage": montage}

    if source_type == "link":
        if not link.strip():
            raise HTTPException(400, "link vazio")
        job_id = jobs.create_job("link", link.strip(), options)
    elif source_type == "upload":
        if file is None:
            raise HTTPException(400, "nenhum arquivo enviado")
        job_id = jobs.create_job("upload", file.filename or "upload", options)
        # Salva o upload dentro da pasta do job e aponta a source para o caminho
        ext = Path(file.filename or "").suffix or ".mp4"
        dst = job_dir(job_id) / f"upload{ext}"
        with open(dst, "wb") as out:
            shutil.copyfileobj(file.file, out)
        jobs.update_job(job_id, source=str(dst))
    else:
        raise HTTPException(400, "source_type invalido")

    jobs.enqueue(job_id)
    return JSONResponse({"id": job_id})


@app.get("/api/jobs")
def api_list_jobs() -> list[dict]:
    return jobs.list_jobs()


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str) -> dict:
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job nao encontrado")
    # Anexa clips.json se existir
    clips_path = job_dir(job_id) / "clips.json"
    if clips_path.exists():
        import json
        job["clips"] = json.loads(clips_path.read_text(encoding="utf-8"))
    return job


@app.post("/api/jobs/{job_id}/resume")
def api_resume(job_id: str) -> dict:
    """Retoma um job apos curadoria manual (cuts.json editado)."""
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job nao encontrado")
    jobs.start_worker(runner.dispatch)  # idempotente
    # Reusa a fila com um runner de retomada
    import threading
    threading.Thread(target=runner.run_from_render, args=(job_id,), daemon=True).start()
    return {"ok": True}


def _safe_job_file(job_id: str, filename: str) -> Path:
    """Resolve um arquivo dentro de clips/ do job, barrando path traversal."""
    base = (job_dir(job_id) / "clips").resolve()
    target = (base / filename).resolve()
    if not str(target).startswith(str(base)):
        raise HTTPException(400, "caminho invalido")
    if not target.exists():
        raise HTTPException(404, "arquivo nao encontrado")
    return target


@app.get("/api/jobs/{job_id}/clips/{filename}")
def api_clip(job_id: str, filename: str) -> FileResponse:
    return FileResponse(_safe_job_file(job_id, filename))


# ---------------------------------------------------------------------------
# Edicao por clipe: preview (sincrono), recaption e revise (assincronos na fila)
# ---------------------------------------------------------------------------
def _clean_overrides(payload: dict) -> dict:
    """Filtra so os campos de override validos e nao-vazios."""
    out = {}
    for k in _CAPTION_OVERRIDE_KEYS:
        v = payload.get(k)
        if v not in (None, "", []):
            out[k] = v
    return out


def _preset_and_transcript(job_id: str) -> tuple[str, str]:
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job nao encontrado")
    preset = job["options"].get("preset", "word_pop")
    transcript_name = runner._transcript_name_for(job_id)
    return preset, transcript_name


def _save_caption_overrides(job_id: str, kind: str, index: int, overrides: dict) -> None:
    """Grava caption_overrides na entrada fonte (cuts.json/montages.json)."""
    name = "montages.json" if kind == "montage" else "cuts.json"
    path = job_dir(job_id) / name
    if not path.exists():
        raise HTTPException(404, f"{name} nao encontrado")
    entries = json.loads(path.read_text(encoding="utf-8"))
    if index < 0 or index >= len(entries):
        raise HTTPException(404, "clipe nao encontrado")
    entries[index]["caption_overrides"] = overrides
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


@app.post("/api/jobs/{job_id}/clips/{kind}/{index}/preview")
def api_preview(job_id: str, kind: str, index: int,
                payload: dict = Body(default={})) -> Response:
    """Retorna 1 frame JPEG com a legenda no estilo pedido (preview ao vivo)."""
    if kind not in ("cut", "montage"):
        raise HTTPException(400, "kind invalido")
    preset, transcript_name = _preset_and_transcript(job_id)
    overrides = _clean_overrides(payload)
    try:
        jpeg = render.preview_frame(job_id, kind, index, preset, transcript_name, overrides)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"preview falhou: {exc}")
    return Response(content=jpeg, media_type="image/jpeg")


@app.post("/api/jobs/{job_id}/clips/{kind}/{index}/recaption")
def api_recaption(job_id: str, kind: str, index: int,
                  payload: dict = Body(default={})) -> dict:
    """Salva o novo estilo de legenda e enfileira o re-render do clipe."""
    if kind not in ("cut", "montage"):
        raise HTTPException(400, "kind invalido")
    overrides = _clean_overrides(payload)
    _save_caption_overrides(job_id, kind, index, overrides)
    jobs.enqueue_task({"type": "edit", "op": "recaption",
                       "job_id": job_id, "kind": kind, "index": index})
    return {"ok": True}


@app.post("/api/jobs/{job_id}/clips/{kind}/{index}/revise")
def api_revise(job_id: str, kind: str, index: int,
               payload: dict = Body(default={})) -> dict:
    """Enfileira uma revisao do corte via Claude (prompt em linguagem natural)."""
    if kind not in ("cut", "montage"):
        raise HTTPException(400, "kind invalido")
    prompt = (payload.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(400, "prompt vazio")
    jobs.enqueue_task({"type": "edit", "op": "revise", "prompt": prompt,
                       "job_id": job_id, "kind": kind, "index": index})
    return {"ok": True}
