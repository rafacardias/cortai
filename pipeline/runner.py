"""Orquestrador: processa um job de ponta a ponta, atualizando o estado.

Injetado no worker (app/jobs.start_worker) via `dispatch`, que roteia tasks:
- {"type":"job"}  -> run_job (pipeline completo)
- {"type":"edit"} -> run_edit (re-render de 1 clipe: recaption ou revise)

Cada estagio atualiza o status para a UI acompanhar. Falha num job marca-o como
erro; falha numa edicao e best-effort (registra no clipe, nao mata o job).
"""
from __future__ import annotations

import json

from app import jobs
from pipeline import curate, ingest, render, transcribe, translate
from pipeline.config import job_dir


def dispatch(task: dict) -> None:
    """Roteia uma task da fila do worker para o handler correto."""
    if task.get("type") == "edit":
        run_edit(task)
    else:
        run_job(task["job_id"])


def run_job(job_id: str) -> None:
    job = jobs.get_job(job_id)
    if job is None:
        return
    opts = job["options"]
    preset = opts.get("preset", "word_pop")
    nicho = opts.get("nicho", "default")
    source_lang = opts.get("source_lang", "auto")
    montage_on = opts.get("montage", True)

    # F1 — Ingestao (para links, tenta tambem baixar a legenda do YouTube)
    jobs.set_status(job_id, jobs.STATUS_INGEST, "Baixando/normalizando video")
    meta = ingest.ingest(job_id, job["source_type"], job["source"], source_lang)
    jobs.update_job(job_id, title=meta["title"])

    # F2 — Transcricao
    jobs.set_status(job_id, jobs.STATUS_TRANSCRIBE, "Transcrevendo (Whisper)")
    transcribe.transcribe(job_id, nicho, source_lang)

    # F3 — Curadoria (cerebro)
    jobs.set_status(job_id, jobs.STATUS_CURATE, "Selecionando cortes (Claude)")
    try:
        curate.curate(job_id, opts.get("num_cuts"))
    except curate.AwaitingManualCuration:
        jobs.set_status(job_id, jobs.STATUS_AWAITING_CURATION,
                        "Aguardando curadoria manual (edite cuts.json)")
        return

    # F3b — Modo Roteiro (aditivo): montagens NAO-lineares. Zero e resultado valido.
    # Best-effort: falha aqui degrada para "so cortes lineares", nunca mata o job.
    if montage_on:
        jobs.set_status(job_id, jobs.STATUS_CURATE, "Compondo roteiros da IA (Claude)")
        try:
            curate.curate_montages(job_id)
        except Exception as exc:  # noqa: BLE001
            print(f"[runner] modo roteiro falhou (segue so com cortes): {exc}")

    # F4+F5+F6 — Legendas + Reframe + Render
    _render_and_finish(job_id, preset)


def run_from_render(job_id: str) -> None:
    """Retoma um job apos curadoria manual (cuts.json ja preenchido)."""
    job = jobs.get_job(job_id)
    if job is None:
        return
    preset = job["options"].get("preset", "word_pop")
    _render_and_finish(job_id, preset)


def _render_and_finish(job_id: str, preset: str) -> None:
    job = jobs.get_job(job_id)
    output_lang = (job["options"].get("output_lang", "original")
                   if job else "original")

    # Saida 'pt': traduz os cortes antes de legendar (se ja for PT, apenas copia)
    transcript_name = "transcript.json"
    if output_lang == "pt":
        jobs.set_status(job_id, jobs.STATUS_TRANSLATE, "Traduzindo cortes para PT-BR (Claude)")
        translate.translate(job_id)
        transcript_name = "transcript_pt.json"

    jobs.set_status(job_id, jobs.STATUS_RENDER, "Gerando clipes verticais legendados")
    clips = render.render(job_id, preset, transcript_name)
    jobs.set_status(job_id, jobs.STATUS_DONE, f"{len(clips)} clipe(s) prontos")


def _transcript_name_for(job_id: str) -> str:
    """Legendas do render usam PT quando a saida do job e PT (senao, original)."""
    job = jobs.get_job(job_id)
    output_lang = (job["options"].get("output_lang", "original")
                   if job else "original")
    return "transcript_pt.json" if output_lang == "pt" else "transcript.json"


def _set_clip_flag(job_id: str, kind: str, index: int, **fields) -> None:
    """Atualiza campos transitorios (ex.: rendering/error) do clipe em clips.json."""
    clips_path = job_dir(job_id) / "clips.json"
    if not clips_path.exists():
        return
    clips = json.loads(clips_path.read_text(encoding="utf-8"))
    for c in clips:
        if c.get("kind", "cut") == kind and c.get("index") == index:
            c.update(fields)
            break
    clips_path.write_text(json.dumps(clips, ensure_ascii=False, indent=2), encoding="utf-8")


def run_edit(task: dict) -> None:
    """Re-renderiza 1 clipe. op='recaption' (novo estilo) ou 'revise' (novo corte).

    Best-effort: qualquer erro fica registrado no proprio clipe (campo 'error'),
    sem derrubar o servidor nem os outros clipes.
    """
    job_id = task["job_id"]
    kind = task.get("kind", "cut")
    index = int(task["index"])
    op = task.get("op", "recaption")

    job = jobs.get_job(job_id)
    if job is None:
        return
    preset = job["options"].get("preset", "word_pop")
    transcript_name = _transcript_name_for(job_id)

    # Sinaliza a UI que este clipe esta sendo reprocessado
    _set_clip_flag(job_id, kind, index, rendering=True, error=None)
    try:
        if op == "revise":
            curate.revise_clip(job_id, kind, index, task.get("prompt", ""))
        # recaption ja teve os overrides salvos na entrada pelo endpoint;
        # render_one le a entrada (com overrides/pieces atuais) e re-renderiza.
        render.render_one(job_id, kind, index, preset, transcript_name)
    except Exception as exc:  # noqa: BLE001
        _set_clip_flag(job_id, kind, index, rendering=False,
                       error=f"{type(exc).__name__}: {exc}")
        print(f"[runner] edicao do clipe {kind}#{index} falhou: {exc}")
