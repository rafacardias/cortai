"""F2 — Transcricao: audio -> transcript.json com timestamps por palavra.

Engine principal: mlx-whisper (Metal/ANE no M1, large-v3-turbo).
Fallback: faster-whisper (CPU int8) se o MLX falhar.

Saida unificada (transcript.json), independente do engine:
[
  {"start": 0.0, "end": 3.2, "text": "...",
   "words": [{"word": "ola", "start": 0.0, "end": 0.3}, ...]},
  ...
]
"""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.config import job_dir, load_config


class TranscribeError(RuntimeError):
    pass


def _initial_prompt(nicho: str) -> str:
    prompts = load_config()["transcribe"].get("nicho_prompts", {})
    return prompts.get(nicho, prompts.get("default", ""))


def _transcribe_mlx(wav: Path, language: str | None, prompt: str) -> tuple[list[dict], str]:
    import mlx_whisper  # import tardio: so carrega se usar MLX

    model = load_config()["transcribe"]["model"]
    result = mlx_whisper.transcribe(
        str(wav),
        path_or_hf_repo=model,
        language=language,  # None = auto-detecta o idioma falado
        word_timestamps=True,
        initial_prompt=prompt or None,
    )
    detected = result.get("language") or language or "??"
    return _normalize_segments(result["segments"]), detected


def _transcribe_faster(wav: Path, language: str | None, prompt: str) -> tuple[list[dict], str]:
    from faster_whisper import WhisperModel  # import tardio

    model_name = load_config()["transcribe"]["faster_model"]
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        str(wav),
        language=language,  # None = auto-detecta
        word_timestamps=True,
        vad_filter=True,
        initial_prompt=prompt or None,
    )
    detected = getattr(info, "language", None) or language or "??"
    out = []
    for seg in segments:  # generator -> materializa
        words = [
            {"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)}
            for w in (seg.words or [])
        ]
        out.append({
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": seg.text.strip(),
            "words": words,
        })
    return out, detected


def _parse_youtube_json3(path: Path) -> list[dict]:
    """Converte legenda YouTube json3 -> schema unificado (segmentos + words).

    Chave da robustez: numa legenda automatica (ASR), cada palavra falada mantem
    SEMPRE o mesmo timestamp absoluto nas varias "janelas rolantes" em que
    aparece. Entao deduplicar por (start_ms, texto) remove as repeticoes e deixa
    cada palavra uma unica vez, com o timing correto. Serve tanto p/ automatica
    quanto p/ legenda manual (que costuma vir 1 cue por linha).
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    events = data.get("events") or []

    raw: list[tuple[int, int, str]] = []  # (start_ms, end_ms, word)
    for ev in events:
        segs = ev.get("segs")
        if not segs:
            continue
        base = int(ev.get("tStartMs", 0) or 0)
        dur = int(ev.get("dDurationMs", 0) or 0)
        # offsets validos dos proximos segs (p/ estimar fim de cada palavra)
        offs = [int(s.get("tOffsetMs", 0) or 0) for s in segs]
        for i, s in enumerate(segs):
            txt = (s.get("utf8") or "").strip()
            if not txt:
                continue
            start_ms = base + offs[i]
            nxt = next((base + offs[j] for j in range(i + 1, len(segs))
                        if (segs[j].get("utf8") or "").strip()), None)
            end_ms = nxt if nxt is not None else (base + dur if dur else start_ms + 300)
            raw.append((start_ms, max(end_ms, start_ms + 1), txt))

    # Dedup por (start_ms arredondado, texto) -> mata as janelas rolantes
    seen: set[tuple[int, str]] = set()
    words: list[dict] = []
    for start_ms, end_ms, txt in sorted(raw, key=lambda r: r[0]):
        key = (round(start_ms / 10) * 10, txt)
        if key in seen:
            continue
        seen.add(key)
        words.append({"word": txt, "start": round(start_ms / 1000, 3),
                      "end": round(end_ms / 1000, 3)})

    if not words:
        return []

    # Agrupa palavras em segmentos por pausa (> 0.7s) — o render reagrupa depois
    segments: list[dict] = []
    cur: list[dict] = [words[0]]
    for w in words[1:]:
        if w["start"] - cur[-1]["end"] > 0.7:
            segments.append(_segment_from_words(cur))
            cur = [w]
        else:
            cur.append(w)
    segments.append(_segment_from_words(cur))
    return segments


def _segment_from_words(words: list[dict]) -> dict:
    return {
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "text": " ".join(w["word"] for w in words),
        "words": words,
    }


def _normalize_segments(segments: list[dict]) -> list[dict]:
    """Normaliza segmentos do formato openai/mlx para o schema unificado."""
    out = []
    for seg in segments:
        words = []
        for w in seg.get("words", []) or []:
            token = (w.get("word") or w.get("text") or "").strip()
            if not token:
                continue
            words.append({
                "word": token,
                "start": round(float(w["start"]), 3),
                "end": round(float(w["end"]), 3),
            })
        out.append({
            "start": round(float(seg["start"]), 3),
            "end": round(float(seg["end"]), 3),
            "text": seg["text"].strip(),
            "words": words,
        })
    return out


def transcribe(job_id: str, nicho: str = "default",
               source_lang: str = "auto") -> list[dict]:
    """Transcreve audio.wav do job. Retorna e persiste transcript.json.

    source_lang: 'auto' detecta o idioma falado; ou forca ('pt','en','es',...).
    Forcar evita erro de deteccao; 'auto' evita legenda embolada em audio
    estrangeiro. O initial_prompt do nicho (vocabulario PT) so entra quando o
    idioma e forcado como PT, para nao enviesar a deteccao/transcricao.
    """
    cfg = load_config()["transcribe"]
    out_dir = job_dir(job_id)

    # Atalho: se houver legenda do YouTube utilizavel, pula o Whisper (gargalo).
    yt_json = out_dir / "yt_subs.json3"
    if cfg.get("prefer_youtube_subs", True) and yt_json.exists():
        try:
            yt_segments = _parse_youtube_json3(yt_json)
        except Exception as exc:  # noqa: BLE001 — parse ruim -> cai no Whisper
            print(f"[transcribe] parse da legenda YT falhou (usa Whisper): {exc}")
            yt_segments = []
        n_words = sum(len(s.get("words", [])) for s in yt_segments)
        if n_words >= cfg.get("yt_subs_min_words", 5):
            (out_dir / "transcript.json").write_text(
                json.dumps(yt_segments, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            lang_file = out_dir / "yt_subs_lang.txt"
            detected = lang_file.read_text(encoding="utf-8").strip() if lang_file.exists() else (
                source_lang if source_lang != "auto" else "??")
            (out_dir / "lang.txt").write_text(detected, encoding="utf-8")
            print(f"[transcribe] usando legenda do YouTube ({n_words} palavras, lang={detected})")
            return yt_segments
        print(f"[transcribe] legenda YT insuficiente ({n_words} palavras) -> Whisper")

    wav = out_dir / "audio.wav"
    if not wav.exists():
        raise TranscribeError("audio.wav nao encontrado (rode a ingestao antes)")

    lang_cfg = source_lang or cfg.get("language", "auto")
    language = None if lang_cfg == "auto" else lang_cfg
    prompt = _initial_prompt(nicho) if language == "pt" else ""
    engine = cfg["engine"]

    try:
        if engine == "mlx":
            segments, detected = _transcribe_mlx(wav, language, prompt)
        else:
            segments, detected = _transcribe_faster(wav, language, prompt)
    except Exception as exc:  # noqa: BLE001
        if engine == "mlx":
            segments, detected = _transcribe_faster(wav, language, prompt)  # fallback
        else:
            raise TranscribeError(f"transcricao falhou: {exc}") from exc

    (out_dir / "transcript.json").write_text(
        json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "lang.txt").write_text(detected, encoding="utf-8")  # idioma detectado
    return segments


if __name__ == "__main__":
    import sys
    jid = sys.argv[1] if len(sys.argv) > 1 else "test"
    nicho = sys.argv[2] if len(sys.argv) > 2 else "default"
    segs = transcribe(jid, nicho)
    print(f"{len(segs)} segmentos transcritos")
