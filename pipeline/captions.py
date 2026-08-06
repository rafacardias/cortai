"""F4 — Legendas: gera arquivo .ass por corte a partir dos word-timestamps.

Dois presets:
- word_pop:   1-N palavras por vez, palavra ativa destacada (cor+escala). Estilo viral.
- clean_line: linhas por frase, sobrio e legivel.

Safe zone (1080x1920): Alignment 2 (baixo-centro) + MarginV alto tira o texto
da barra inferior; largura limitada + centralizado horizontal libera a faixa
direita de icones. Coordenadas casam com PlayResX/Y = frame do corte.
"""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.config import job_dir, load_config


def _ts(seconds: float) -> str:
    """Segundos -> H:MM:SS.cs (formato ASS)."""
    if seconds < 0:
        seconds = 0.0
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def words_in_range(segments: list[dict], start: float, end: float) -> list[dict]:
    """Palavras dentro de [start,end], com timestamps reposicionados (corte=0)."""
    out = []
    for seg in segments:
        for w in seg.get("words", []):
            if w["start"] >= start - 0.05 and w["end"] <= end + 0.05:
                out.append({
                    "word": w["word"],
                    "start": max(0.0, w["start"] - start),
                    "end": max(0.0, w["end"] - start),
                })
    return out


def words_in_montage(segments: list[dict], pieces: list[dict]) -> list[dict]:
    """Palavras de uma montagem NAO-linear, rebaseadas para a timeline concatenada.

    Diferente de `words_in_range` (um unico offset), aqui a montagem costura N
    trechos nao-contiguos. Caminhamos os pieces na ordem, mantendo um `offset`
    cumulativo (= soma das duracoes dos pieces anteriores). As palavras de cada
    piece sao reposicionadas para `local = (w.start - piece.start) + offset`,
    de modo que a lista final case exatamente com o seg.mp4 concatenado.
    """
    out: list[dict] = []
    offset = 0.0
    for p in pieces:
        p_start, p_end = float(p["start"]), float(p["end"])
        for seg in segments:
            for w in seg.get("words", []):
                if w["start"] >= p_start - 0.05 and w["end"] <= p_end + 0.05:
                    out.append({
                        "word": w["word"],
                        "start": max(0.0, (w["start"] - p_start) + offset),
                        "end": max(0.0, (w["end"] - p_start) + offset),
                    })
        offset += max(0.0, p_end - p_start)
    return out


def _header(cfg: dict, style_line: str) -> str:
    return (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {cfg['frame_w']}\n"
        f"PlayResY: {cfg['frame_h']}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
        "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        f"{style_line}\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text\n"
    )


def _margins(cfg: dict) -> tuple[int, int]:
    """MarginL/R iguais para centralizar e limitar largura (libera icones)."""
    usable = cfg["frame_w"] * cfg["max_width_pct"] / 100
    side = int((cfg["frame_w"] - usable) / 2)
    # Garante folga extra na direita nao e necessaria pois texto e centralizado.
    return side, side


def _dialogue(start: float, end: float, text: str) -> str:
    return f"Dialogue: 0,{_ts(start)},{_ts(end)},main,,0,0,0,,{text}\n"


def _build_word_pop(words: list[dict], cfg: dict) -> str:
    p = cfg["word_pop"]
    ml, mr = _margins(cfg)
    style = (
        f"Style: main,{p['font']},{p['fontsize']},{p['primary_color']},"
        f"{p['highlight_color']},&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,"
        f"{p['outline']},{p['shadow']},2,{ml},{mr},{cfg['margin_v']},1"
    )
    events = []
    n = p["words_per_group"]
    hl = p["highlight_color"]
    groups = [words[i:i + n] for i in range(0, len(words), n)]
    for group in groups:
        for i, w in enumerate(group):
            seg_start = w["start"]
            seg_end = group[i + 1]["start"] if i + 1 < len(group) else w["end"]
            if seg_end <= seg_start:
                seg_end = seg_start + 0.15
            parts = []
            for j, gw in enumerate(group):
                token = gw["word"].upper() if p["uppercase"] else gw["word"]
                if j == i:
                    # Palavra ativa: cor de destaque + leve escala; \r reseta.
                    parts.append(f"{{\\c{hl}\\fscx112\\fscy112}}{token}{{\\r}}")
                else:
                    parts.append(token)
            events.append(_dialogue(seg_start, seg_end, " ".join(parts)))
    return _header(cfg, style) + "".join(events)


def _build_clean_line(words: list[dict], cfg: dict) -> str:
    p = cfg["clean_line"]
    ml, mr = _margins(cfg)
    style = (
        f"Style: main,{p['font']},{p['fontsize']},{p['primary_color']},"
        f"&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,"
        f"{p['outline']},{p['shadow']},2,{ml},{mr},{cfg['margin_v']},1"
    )
    events = []
    line: list[dict] = []
    line_len = 0
    max_chars = p["max_chars_per_line"]

    def flush(chunk: list[dict]) -> None:
        if not chunk:
            return
        text = " ".join(w["word"] for w in chunk)
        if p["uppercase"]:
            text = text.upper()
        events.append(_dialogue(chunk[0]["start"], chunk[-1]["end"], text))

    for w in words:
        if line_len + len(w["word"]) + 1 > max_chars and line:
            flush(line)
            line, line_len = [], 0
        line.append(w)
        line_len += len(w["word"]) + 1
    flush(line)
    return _header(cfg, style) + "".join(events)


def build_ass(job_id: str, cut_index: int, cut: dict, preset: str) -> Path:
    """Gera o .ass de um corte. Retorna o caminho do arquivo."""
    cfg = load_config()["captions"]
    out_dir = job_dir(job_id)
    segments = json.loads((out_dir / "transcript.json").read_text(encoding="utf-8"))
    words = words_in_range(segments, cut["start"], cut["end"])

    if preset == "clean_line":
        content = _build_clean_line(words, cfg)
    else:
        content = _build_word_pop(words, cfg)

    ass_path = out_dir / f"cut_{cut_index}.ass"
    ass_path.write_text(content, encoding="utf-8")
    return ass_path


if __name__ == "__main__":
    import sys
    jid = sys.argv[1]
    preset = sys.argv[2] if len(sys.argv) > 2 else "word_pop"
    cuts = json.loads((job_dir(jid) / "cuts.json").read_text(encoding="utf-8"))
    for idx, c in enumerate(cuts):
        path = build_ass(jid, idx, c, preset)
        print("gerado:", path)
