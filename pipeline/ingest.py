"""F1 — Ingestao: baixa (yt-dlp) ou recebe upload, normaliza para mp4 + wav.

Hardening contra throttling do YouTube:
- --cookies-from-browser: autentica como usuario real (evita bloqueio/limite)
- --sleep-*: humaniza o ritmo de requests
- --concurrent-fragments: mantem velocidade paralelizando fragmentos
- --rm-cache-dir + retry: se um download falhar por cache corrompido
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from pipeline.config import job_dir, load_config


class IngestError(RuntimeError):
    pass


def _run(cmd: list[str], desc: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise IngestError(f"{desc} falhou (exit {proc.returncode}):\n{proc.stderr[-2000:]}")
    return proc


def _download_youtube(url: str, out_dir: Path) -> tuple[Path, str]:
    """Baixa o video do YouTube com flags anti-throttling. Retorna (mp4, titulo)."""
    cfg = load_config()["ingest"]
    out_tmpl = str(out_dir / "source.%(ext)s")
    height = cfg["max_height"]

    base = [
        "yt-dlp",
        "-f", f"bestvideo[height<={height}]+bestaudio/best[height<={height}]",
        "--merge-output-format", "mp4",
        "--sleep-requests", str(cfg["sleep_requests"]),
        "--sleep-interval", str(cfg["sleep_interval"]),
        "--max-sleep-interval", str(cfg["max_sleep_interval"]),
        "--concurrent-fragments", str(cfg["concurrent_fragments"]),
        "--no-playlist",
        "-o", out_tmpl,
    ]
    browser = cfg.get("cookies_from_browser") or ""
    if browser:
        base += ["--cookies-from-browser", browser]

    try:
        _run(base + [url], "yt-dlp download")
    except IngestError:
        # Retry uma vez apos limpar cache (causa comum de falha intermitente)
        subprocess.run(["yt-dlp", "--rm-cache-dir"], capture_output=True, text=True)
        _run(base + [url], "yt-dlp download (retry)")

    mp4 = out_dir / "source.mp4"
    if not mp4.exists():
        raise IngestError("download concluiu mas source.mp4 nao foi encontrado")

    # Titulo do video (metadata) para exibir na UI
    title = url
    meta = subprocess.run(
        ["yt-dlp", "--no-playlist", "--print", "%(title)s", url],
        capture_output=True, text=True,
    )
    if meta.returncode == 0 and meta.stdout.strip():
        title = meta.stdout.strip()
    return mp4, title


def _fetch_youtube_subs(url: str, out_dir: Path, source_lang: str) -> None:
    """Baixa a legenda do YouTube (json3) para yt_subs.json3, se existir.

    Best-effort: qualquer falha aqui apenas significa "sem legenda YT" -> o
    pipeline cai no Whisper. Escolhe o idioma (forcado ou o original do video) e
    prefere legenda MANUAL do criador; senao usa a automatica (ASR).
    """
    cfg = load_config()["ingest"]
    browser = cfg.get("cookies_from_browser") or ""
    cookie_flag = ["--cookies-from-browser", browser] if browser else []

    # 1) Metadados: idiomas de legenda disponiveis + idioma do video
    meta = subprocess.run(
        ["yt-dlp", "--no-playlist", "--skip-download", "--dump-json", *cookie_flag, url],
        capture_output=True, text=True,
    )
    if meta.returncode != 0 or not meta.stdout.strip():
        return
    try:
        info = json.loads(meta.stdout)
    except json.JSONDecodeError:
        return

    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    # Idioma alvo: forcado (pt/en/...) ou o original detectado pelo yt-dlp
    lang = source_lang if source_lang and source_lang != "auto" else (
        info.get("language") or next(iter(manual), None) or next(iter(auto), None)
    )
    if not lang:
        return

    # Prefere manual; cai na automatica. (--write-auto-subs cobre a ASR.)
    is_manual = lang in manual
    out_tmpl = str(out_dir / "ytsub.%(ext)s")
    sub_cmd = [
        "yt-dlp", "--no-playlist", "--skip-download",
        "--write-subs" if is_manual else "--write-auto-subs",
        "--sub-langs", lang, "--sub-format", "json3",
        "-o", out_tmpl, *cookie_flag, url,
    ]
    if subprocess.run(sub_cmd, capture_output=True, text=True).returncode != 0:
        return

    # yt-dlp grava algo como ytsub.<lang>.json3 — localiza e normaliza o nome
    hits = list(out_dir.glob("ytsub*.json3"))
    if not hits:
        return
    hits[0].replace(out_dir / "yt_subs.json3")
    (out_dir / "yt_subs_lang.txt").write_text(lang, encoding="utf-8")


def _normalize_upload(src: Path, out_dir: Path) -> Path:
    """Copia/remuxa upload para source.mp4."""
    dst = out_dir / "source.mp4"
    if src.suffix.lower() == ".mp4":
        shutil.copy2(src, dst)
    else:
        # Remux/transcode leve para mp4 (garante compat com o pipeline)
        _run(["ffmpeg", "-y", "-i", str(src), "-c:v", "libx264", "-c:a", "aac",
              str(dst)], "ffmpeg remux upload")
    return dst


def extract_audio(mp4: Path, out_dir: Path) -> Path:
    """Extrai audio 16kHz mono wav para o Whisper."""
    wav = out_dir / "audio.wav"
    _run(["ffmpeg", "-y", "-i", str(mp4), "-vn", "-ac", "1", "-ar", "16000",
          str(wav)], "ffmpeg extract audio")
    return wav


def detect_scenes(mp4: Path, out_dir: Path) -> list[float]:
    """Detecta cortes de cena (timestamps em s). Usado no reframe p/ resetar tracking."""
    cfg = load_config()["ingest"]
    thr = cfg["scene_threshold"]
    proc = subprocess.run(
        ["ffmpeg", "-i", str(mp4), "-filter:v",
         f"select='gt(scene,{thr})',showinfo", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    scenes: list[float] = []
    for line in proc.stderr.splitlines():
        if "pts_time:" in line:
            try:
                t = float(line.split("pts_time:")[1].split()[0])
                scenes.append(round(t, 3))
            except (IndexError, ValueError):
                continue
    (out_dir / "scenes.json").write_text(json.dumps(scenes), encoding="utf-8")
    return scenes


def ingest(job_id: str, source_type: str, source: str,
           source_lang: str = "auto") -> dict:
    """Ponto de entrada da F1. Retorna metadados (title, paths).

    Para links, tenta baixar a legenda do YouTube (best-effort) — se vier, a
    transcricao pode pular o Whisper.
    """
    out_dir = job_dir(job_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    if source_type == "link":
        mp4, title = _download_youtube(source, out_dir)
        try:
            _fetch_youtube_subs(source, out_dir, source_lang)
        except Exception as exc:  # noqa: BLE001 — sem legenda YT nao e erro fatal
            print(f"[ingest] legenda YT indisponivel (segue com Whisper): {exc}")
    elif source_type == "upload":
        mp4 = _normalize_upload(Path(source), out_dir)
        title = Path(source).stem
    else:
        raise IngestError(f"source_type invalido: {source_type}")

    wav = extract_audio(mp4, out_dir)
    detect_scenes(mp4, out_dir)
    return {"title": title, "mp4": str(mp4), "wav": str(wav)}


if __name__ == "__main__":
    # Teste CLI: python -m pipeline.ingest <link|caminho> <job_id>
    import sys
    src = sys.argv[1]
    jid = sys.argv[2] if len(sys.argv) > 2 else "test"
    st = "link" if src.startswith("http") else "upload"
    print(json.dumps(ingest(jid, st, src), indent=2, ensure_ascii=False))
