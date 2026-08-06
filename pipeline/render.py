"""F6 — Render: gera o clipe final 9:16 de cada corte.

Fluxo por corte (passe unico de crop, evita sendcmd/zoompan):
1. Extrai o segmento [start,end] do source.mp4 (video+audio juntos -> seg.mp4).
2. OpenCV decodifica seg.mp4, o SubjectTracker guia o crop 9:16 frame a frame.
3. Frames crus (bgr24) sao enviados por pipe ao ffmpeg, que queima a legenda ASS
   e codifica por hardware (h264_videotoolbox), muxando o audio do seg.mp4.

Retorna metadados dos clipes para a UI (path, score, titulo, thumb).
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2

from pipeline.caption_render import CaptionRenderer
from pipeline.config import job_dir, load_config
from pipeline.reframe import SubjectTracker, crop_window


class RenderError(RuntimeError):
    pass


def _extract_segment(source: Path, start: float, end: float, seg: Path) -> None:
    dur = max(0.1, end - start)
    proc = subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", str(source),
         "-t", f"{dur:.3f}", "-c:v", "libx264", "-preset", "veryfast",
         "-c:a", "aac", str(seg)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RenderError(f"extracao do segmento falhou:\n{proc.stderr[-1500:]}")


def _scene_cuts_in(scenes: list[float], start: float, end: float) -> list[float]:
    """Cortes de cena (relativos ao inicio do corte) dentro do intervalo."""
    return [s - start for s in scenes if start < s < end]


def _concat_segments(parts: list[Path], out: Path) -> None:
    """Concatena N segmentos (mesmo codec) num unico mp4 via concat demuxer.

    Todos os pieces sao extraidos com o mesmo encoder (libx264+aac), entao o
    `-c copy` no demuxer e seguro e barato (sem re-encode nesta etapa).
    """
    listfile = out.parent / f"{out.stem}_concat.txt"
    listfile.write_text(
        "".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8"
    )
    proc = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listfile),
         "-c", "copy", str(out)],
        capture_output=True, text=True,
    )
    listfile.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RenderError(f"concat dos trechos falhou:\n{proc.stderr[-1500:]}")


def _process_seg(job_id: str, seg: Path, cut: dict, preset: str,
                 reset_marks: list[float], transcript_name: str,
                 out_path: Path, thumb_path: Path,
                 overrides: dict | None = None) -> None:
    """Loop compartilhado: decodifica seg, enquadra 9:16, queima legenda, encoda.

    `reset_marks` = tempos LOCAIS (s) em que o tracker deve resetar (cortes de
    cena, no linear; fronteiras entre trechos, na montagem).
    `overrides` = ajustes de legenda por clipe (cor/tamanho/posicao).
    """
    cfg = load_config()
    rcfg, rncfg = cfg["render"], cfg["reframe"]
    tgt_w, tgt_h = rncfg["target_w"], rncfg["target_h"]
    out_dir = job_dir(job_id)

    captions = CaptionRenderer(job_id, cut, preset, transcript_name, overrides)

    cap = cv2.VideoCapture(str(seg))
    if not cap.isOpened():
        raise RenderError(f"nao consegui abrir {seg}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # stderr vai para arquivo (nao PIPE) para evitar deadlock em videos longos:
    # se o buffer do pipe de stderr enche, o ffmpeg trava e bloqueia nosso write.
    err_log = out_dir / f"ff_{out_path.stem}.log"
    err_fh = open(err_log, "wb")
    # Legendas ja sao desenhadas nos frames (Pillow); ffmpeg so encoda + muxa audio.
    ff = subprocess.Popen(
        ["ffmpeg", "-y",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{tgt_w}x{tgt_h}",
         "-r", f"{fps}", "-i", "-",
         "-i", str(seg),
         "-map", "0:v", "-map", "1:a?",
         "-c:v", rcfg["video_codec"], "-b:v", rcfg["bitrate"],
         "-c:a", rcfg["audio_codec"], "-b:a", rcfg["audio_bitrate"],
         "-pix_fmt", "yuv420p", "-shortest", str(out_path)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_fh,
    )

    tracker = SubjectTracker()
    marks = list(reset_marks)
    frame_idx = 0
    thumb_saved = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_idx / fps
            # Reset de tracking ao cruzar corte de cena / emenda de trecho
            if marks and t >= marks[0]:
                tracker.reset()
                marks.pop(0)
            cx, cy = tracker.update(frame)
            x, y, cw, ch = crop_window(cx, cy, src_w, src_h, tgt_w, tgt_h)
            crop = frame[y:y + ch, x:x + cw]
            resized = cv2.resize(crop, (tgt_w, tgt_h), interpolation=cv2.INTER_AREA)
            # Legenda desenhada sobre o frame ja enquadrado (safe zone)
            resized = captions.draw(resized, t)
            # Thumbnail no gancho (~1s dentro do corte)
            if not thumb_saved and t >= 1.0:
                cv2.imwrite(str(thumb_path), resized)
                thumb_saved = True
            try:
                ff.stdin.write(resized.tobytes())
            except BrokenPipeError:
                break
            frame_idx += 1
    finally:
        cap.release()
        if ff.stdin:
            ff.stdin.close()      # sinaliza EOF ao ffmpeg
        ff.wait()
        err_fh.close()

    if ff.returncode != 0:
        tail = err_log.read_text(errors="replace")[-1500:]
        raise RenderError(f"ffmpeg encode falhou:\n{tail}")
    err_log.unlink(missing_ok=True)


def _render_cut(job_id: str, idx: int, cut: dict, preset: str,
                scenes: list[float], transcript_name: str) -> dict:
    out_dir = job_dir(job_id)
    source = out_dir / "source.mp4"
    seg = out_dir / f"seg_{idx}.mp4"
    _extract_segment(source, cut["start"], cut["end"], seg)

    score = int(cut.get("score", 0))
    out_path = out_dir / "clips" / f"cut_{idx}_score{score:02d}.mp4"
    thumb_path = out_dir / "clips" / f"cut_{idx}.jpg"
    scene_marks = _scene_cuts_in(scenes, cut["start"], cut["end"])
    overrides = cut.get("caption_overrides")  # ajustes salvos por clipe, se houver
    try:
        _process_seg(job_id, seg, cut, preset, scene_marks, transcript_name,
                     out_path, thumb_path, overrides)
    finally:
        seg.unlink(missing_ok=True)

    return {
        "index": idx,
        "kind": "cut",
        "file": str(out_path.relative_to(job_dir(job_id).parent.parent)),
        "score": score,
        "titulo": cut.get("titulo", ""),
        "justificativa": cut.get("justificativa", ""),
        "hashtags": cut.get("hashtags", []),
        "thumb": f"cut_{idx}.jpg",
        "start": cut["start"],
        "end": cut["end"],
        "caption_overrides": cut.get("caption_overrides"),
    }


def _render_montage(job_id: str, idx: int, montage: dict, preset: str,
                    transcript_name: str) -> dict:
    """Renderiza uma montagem NAO-linear: extrai cada trecho, concatena e processa.

    O tracker reseta na fronteira de cada trecho (marks cumulativos), pela mesma
    via dos cortes de cena, evitando arrasto da camera na emenda.
    """
    out_dir = job_dir(job_id)
    source = out_dir / "source.mp4"
    pieces = montage["pieces"]

    parts: list[Path] = []
    reset_marks: list[float] = []
    offset = 0.0
    for k, p in enumerate(pieces):
        part = out_dir / f"seg_m{idx}_{k}.mp4"
        _extract_segment(source, p["start"], p["end"], part)
        parts.append(part)
        if k > 0:  # fronteira ANTES deste trecho (nao no inicio absoluto)
            reset_marks.append(offset)
        offset += max(0.0, float(p["end"]) - float(p["start"]))

    seg = out_dir / f"seg_m{idx}.mp4"
    overrides = montage.get("caption_overrides")  # ajustes salvos por clipe
    try:
        _concat_segments(parts, seg)
        score = int(montage.get("score", 0))
        out_path = out_dir / "clips" / f"montage_{idx}_score{score:02d}.mp4"
        thumb_path = out_dir / "clips" / f"montage_{idx}.jpg"
        _process_seg(job_id, seg, montage, preset, reset_marks, transcript_name,
                     out_path, thumb_path, overrides)
    finally:
        seg.unlink(missing_ok=True)
        for part in parts:
            part.unlink(missing_ok=True)

    return {
        "index": idx,
        "kind": "montage",
        "file": str(out_path.relative_to(job_dir(job_id).parent.parent)),
        "score": score,
        "titulo": montage.get("titulo", ""),
        "justificativa": montage.get("justificativa", ""),
        "hashtags": montage.get("hashtags", []),
        "cta": montage.get("cta", ""),
        "thumb": f"montage_{idx}.jpg",
        "pieces": pieces,
        "caption_overrides": montage.get("caption_overrides"),
    }


def render(job_id: str, preset: str,
           transcript_name: str = "transcript.json") -> list[dict]:
    """Renderiza cortes lineares (cuts.json) e montagens (montages.json).

    Persiste clips.json com ambos; cada entrada carrega `kind` para a UI rotular.
    """
    out_dir = job_dir(job_id)
    cuts = json.loads((out_dir / "cuts.json").read_text(encoding="utf-8"))
    scenes_path = out_dir / "scenes.json"
    scenes = json.loads(scenes_path.read_text(encoding="utf-8")) if scenes_path.exists() else []

    montages_path = out_dir / "montages.json"
    montages = (json.loads(montages_path.read_text(encoding="utf-8"))
                if montages_path.exists() else [])

    results = []
    for idx, cut in enumerate(cuts):
        results.append(_render_cut(job_id, idx, cut, preset, scenes, transcript_name))
    for idx, montage in enumerate(montages):
        results.append(_render_montage(job_id, idx, montage, preset, transcript_name))

    (out_dir / "clips.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return results


def preview_frame(job_id: str, kind: str, index: int, preset: str,
                  transcript_name: str, overrides: dict | None = None) -> bytes:
    """Gera 1 frame JPEG do clipe com a legenda no estilo escolhido (preview ao vivo).

    Usa center-crop 9:16 (SEM tracking) por velocidade — serve para avaliar a
    ESTETICA da legenda (cor/tamanho/posicao), nao o enquadramento final.
    """
    cfg = load_config()
    rncfg = cfg["reframe"]
    tgt_w, tgt_h = rncfg["target_w"], rncfg["target_h"]
    out_dir = job_dir(job_id)
    source = out_dir / "source.mp4"

    src_name = "montages.json" if kind == "montage" else "cuts.json"
    entries = json.loads((out_dir / src_name).read_text(encoding="utf-8"))
    if index < 0 or index >= len(entries):
        raise RenderError(f"indice {index} fora de {src_name}")
    entry = entries[index]

    # Instante representativo: ~1s dentro do (primeiro) trecho
    if kind == "montage":
        abs_t = float(entry["pieces"][0]["start"]) + 1.0
    else:
        abs_t = float(entry["start"]) + 1.0

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RenderError("nao consegui abrir source.mp4 para preview")
    cap.set(cv2.CAP_PROP_POS_MSEC, abs_t * 1000.0)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not ok:
        raise RenderError("nao consegui ler frame para preview")

    # Center-crop 9:16 (reusa crop_window com centro no meio do frame)
    x, y, cw, ch = crop_window(src_w / 2, src_h / 2, src_w, src_h, tgt_w, tgt_h)
    crop = frame[y:y + ch, x:x + cw]
    resized = cv2.resize(crop, (tgt_w, tgt_h), interpolation=cv2.INTER_AREA)

    captions = CaptionRenderer(job_id, entry, preset, transcript_name, overrides)
    # Desenha no instante local do 1o grupo de legenda (garante texto visivel)
    t_local = (captions.segments[0].start + 0.05) if captions.segments else 1.0
    resized = captions.draw(resized, t_local)

    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RenderError("falha ao codificar JPEG do preview")
    return buf.tobytes()


def render_one(job_id: str, kind: str, index: int, preset: str,
               transcript_name: str = "transcript.json") -> dict:
    """Re-renderiza UM clipe (edicao por clipe) e atualiza clips.json no lugar.

    Le a entrada fonte (cuts.json/montages.json) — ja com eventuais
    `caption_overrides`/pieces revisados — e substitui a entrada correspondente
    em clips.json (match por kind+index). Retorna a metadata atualizada.
    """
    out_dir = job_dir(job_id)
    src_name = "montages.json" if kind == "montage" else "cuts.json"
    entries = json.loads((out_dir / src_name).read_text(encoding="utf-8"))
    if index < 0 or index >= len(entries):
        raise RenderError(f"indice {index} fora de {src_name} ({len(entries)} itens)")
    entry = entries[index]

    if kind == "montage":
        clip = _render_montage(job_id, index, entry, preset, transcript_name)
    else:
        scenes_path = out_dir / "scenes.json"
        scenes = (json.loads(scenes_path.read_text(encoding="utf-8"))
                  if scenes_path.exists() else [])
        clip = _render_cut(job_id, index, entry, preset, scenes, transcript_name)

    # Substitui a entrada em clips.json (mantendo a ordem/posicao das demais).
    # `ver` incrementa a cada re-render -> cache-bust do <video> na UI (o arquivo
    # mantem o mesmo nome, entao sem isso o browser mostraria a versao em cache).
    clips_path = out_dir / "clips.json"
    clips = json.loads(clips_path.read_text(encoding="utf-8")) if clips_path.exists() else []
    replaced = False
    for i, c in enumerate(clips):
        if c.get("kind", "cut") == kind and c.get("index") == index:
            clip["ver"] = int(c.get("ver", 0)) + 1
            clips[i] = clip
            replaced = True
            break
    if not replaced:
        clip["ver"] = 1
        clips.append(clip)
    clips_path.write_text(json.dumps(clips, ensure_ascii=False, indent=2), encoding="utf-8")
    return clip


if __name__ == "__main__":
    import sys
    jid = sys.argv[1]
    preset = sys.argv[2] if len(sys.argv) > 2 else "word_pop"
    clips = render(jid, preset)
    print(json.dumps(clips, indent=2, ensure_ascii=False))
