"""Renderizacao de legendas em Python (Pillow), desenhada sobre cada frame.

Por que nao ASS/ffmpeg: o ffmpeg local foi compilado sem libass/libfreetype
(sem os filtros ass/subtitles/drawtext). Desenhar via Pillow no loop do OpenCV
que ja existe torna as legendas independentes de como o ffmpeg foi compilado —
mais robusto e portatil. Fontes vem do sistema (macOS: Arial Black/Bold).

Estilos:
- word_pop:   grupos de N palavras; palavra ativa em cor de destaque + maior.
- clean_line: frases quebradas por largura; texto uniforme.

Safe zone: o bloco fica dentro de uma caixa central estreita (max_width_pct),
com margens generosas dos dois lados e um leve deslocamento para a esquerda
(side_bias_px) — assim nao encosta nos icones de curtir/comentar/compartilhar
(que ficam na faixa direita). A fonte encolhe por grupo (auto_fit) para caber.
Base do texto a `margin_v` px do rodape (livre da barra inferior).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pipeline.captions import words_in_montage, words_in_range
from pipeline.config import job_dir, load_config

_FONT_DIRS = [
    "/System/Library/Fonts/Supplemental",
    "/System/Library/Fonts",
    "/Library/Fonts",
]
_SPACE = 18  # espaco entre palavras (px, na escala base)


def _resolve_font_path(name: str) -> str | None:
    """Encontra o TTF do sistema para um nome de fonte; cai em Arial Black/Bold."""
    for cand in [f"{name}.ttf", f"{name}.ttc", "Arial Black.ttf", "Arial Bold.ttf"]:
        for d in _FONT_DIRS:
            p = Path(d) / cand
            if p.exists():
                return str(p)
    return None


def _ass_color_to_rgb(ass: str) -> tuple[int, int, int]:
    """Converte cor ASS &HAABBGGRR -> (R,G,B)."""
    hexpart = ass.replace("&H", "").replace("&", "").zfill(8)[-6:]
    bb, gg, rr = hexpart[0:2], hexpart[2:4], hexpart[4:6]
    return int(rr, 16), int(gg, 16), int(bb, 16)


def _hex_to_rgb(hexcolor: str) -> tuple[int, int, int]:
    """Converte cor web #RRGGBB (ou RRGGBB) -> (R,G,B). Usado nos overrides da UI."""
    h = hexcolor.lstrip("#")
    if len(h) == 3:  # forma curta #RGB
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


class _Segment:
    __slots__ = ("start", "end", "words", "base_size", "hi_size")

    def __init__(self, start: float, end: float, words: list[dict]):
        self.start = start
        self.end = end
        self.words = words
        self.base_size = 0
        self.hi_size = 0


class CaptionRenderer:
    """Desenha legendas sobre frames BGR (numpy). Instanciar por corte."""

    def __init__(self, job_id: str, cut: dict, preset: str,
                 transcript_name: str = "transcript.json",
                 overrides: dict | None = None):
        cfg = load_config()["captions"]
        ov = overrides or {}
        self.cfg = cfg
        self.preset = preset
        self.frame_w = cfg["frame_w"]
        self.frame_h = cfg["frame_h"]
        # Posicao vertical: override por clipe tem prioridade sobre a config global.
        self.margin_v = int(ov.get("margin_v") or cfg["margin_v"])
        self.side_bias = cfg.get("side_bias_px", 0)
        self.auto_fit = cfg.get("auto_fit", True)
        self.safe_w = int(cfg["frame_w"] * cfg["max_width_pct"] / 100)

        segments = json.loads(
            (job_dir(job_id) / transcript_name).read_text(encoding="utf-8")
        )
        # Montagem (modo roteiro) usa rebase por pedaco; corte linear, offset unico.
        if "pieces" in cut:
            self.words = words_in_montage(segments, cut["pieces"])
            self.total_dur = sum(
                max(0.0, float(p["end"]) - float(p["start"])) for p in cut["pieces"]
            )
        else:
            self.words = words_in_range(segments, cut["start"], cut["end"])
            self.total_dur = max(0.0, float(cut.get("end", 0)) - float(cut.get("start", 0)))

        # CTA opcional (card final, texto na tela — sem voz sintetica).
        self.cta = (cut.get("cta") or "").strip()
        self.cta_tail = 2.5  # segundos finais em que o CTA aparece

        pcfg = cfg[preset]
        self.uppercase = pcfg["uppercase"]
        self.outline = pcfg["outline"]
        # Tamanho: font_scale (override por clipe) multiplica a fonte base.
        scale = float(ov.get("font_scale") or 1.0)
        self.base_fontsize = max(24, int(pcfg["fontsize"] * scale))
        self.hi_ratio = 1.12 if preset == "word_pop" else 1.0
        # Cores: override hex (#RRGGBB) tem prioridade; senao usa a config (ASS).
        self.primary = (_hex_to_rgb(ov["primary_color"]) if ov.get("primary_color")
                        else _ass_color_to_rgb(pcfg["primary_color"]))
        if ov.get("highlight_color"):
            self.highlight = _hex_to_rgb(ov["highlight_color"])
        elif preset == "word_pop":
            self.highlight = _ass_color_to_rgb(pcfg["highlight_color"])
        else:
            self.highlight = self.primary

        self.font_path = _resolve_font_path(pcfg["font"])
        self._font_cache: dict[int, ImageFont.FreeTypeFont] = {}
        # ImageDraw de rascunho so para medir texto
        self._scratch = ImageDraw.Draw(Image.new("RGB", (10, 10)))

        self.segments = self._build_segments()
        for seg in self.segments:
            self._fit_segment(seg)

    # ---- fontes -----------------------------------------------------------
    def _font(self, size: int) -> ImageFont.FreeTypeFont:
        size = max(12, size)
        if size not in self._font_cache:
            if self.font_path:
                self._font_cache[size] = ImageFont.truetype(self.font_path, size)
            else:
                self._font_cache[size] = ImageFont.load_default()
        return self._font_cache[size]

    def _word_width(self, token: str, size: int) -> float:
        f = self._font(size)
        bbox = self._scratch.textbbox((0, 0), token, font=f, stroke_width=self.outline)
        return bbox[2] - bbox[0]

    def _line_width(self, words: list[dict], base: int, hi: int,
                    active: int) -> float:
        """Largura total do grupo, com a palavra `active` na fonte maior."""
        total = 0.0
        for i, w in enumerate(words):
            size = hi if i == active else base
            total += self._word_width(self._text(w["word"]), size) + _SPACE
        return total - _SPACE

    def _fit_segment(self, seg: _Segment) -> None:
        """Define base_size/hi_size do grupo para caber na safe box (auto_fit).

        Considera o pior caso (a palavra mais larga sendo a ativa/maior), para
        que a legenda nunca ultrapasse a caixa segura independentemente de qual
        palavra esteja destacada no instante.
        """
        base = self.base_fontsize
        hi = int(base * self.hi_ratio)
        if not self.auto_fit or not seg.words:
            seg.base_size, seg.hi_size = base, hi
            return
        # Pior caso: a palavra mais larga esta destacada
        widest = max(range(len(seg.words)),
                     key=lambda i: self._word_width(self._text(seg.words[i]["word"]), base))
        worst = self._line_width(seg.words, base, hi, widest)
        if worst > self.safe_w:
            scale = self.safe_w / worst
            base = max(24, int(base * scale))
            hi = int(base * self.hi_ratio)
        seg.base_size, seg.hi_size = base, hi

    # ---- segmentos --------------------------------------------------------
    def _build_segments(self) -> list[_Segment]:
        if not self.words:
            return []
        if self.preset == "clean_line":
            groups = self._chunk_by_chars()
        else:
            groups = self._pack_word_pop()
        segs = []
        for i, g in enumerate(groups):
            start = g[0]["start"]
            end = groups[i + 1][0]["start"] if i + 1 < len(groups) else g[-1]["end"]
            segs.append(_Segment(start, max(end, start + 0.1), g))
        return segs

    def _pack_word_pop(self) -> list[list[dict]]:
        """Agrupa palavras por LARGURA (nao numero fixo): mantem a fonte grande,
        usando menos palavras por grupo quando elas sao longas. So encolhe (via
        _fit_segment) o caso raro de uma unica palavra que sozinha estoura a caixa."""
        max_n = self.cfg["word_pop"]["words_per_group"]
        base = self.base_fontsize
        hi = int(base * self.hi_ratio)
        groups, cur = [], []
        for w in self.words:
            cand = cur + [w]
            widest = max(range(len(cand)),
                         key=lambda i: self._word_width(self._text(cand[i]["word"]), base))
            fits = self._line_width(cand, base, hi, widest) <= self.safe_w
            if cur and (len(cand) > max_n or not fits):
                groups.append(cur)
                cur = [w]
            else:
                cur = cand
        if cur:
            groups.append(cur)
        return groups

    def _chunk_by_chars(self) -> list[list[dict]]:
        max_chars = self.cfg["clean_line"]["max_chars_per_line"]
        groups, line, length = [], [], 0
        for w in self.words:
            if length + len(w["word"]) + 1 > max_chars and line:
                groups.append(line)
                line, length = [], 0
            line.append(w)
            length += len(w["word"]) + 1
        if line:
            groups.append(line)
        return groups

    def _text(self, token: str) -> str:
        return token.upper() if self.uppercase else token

    def _active_index(self, seg: _Segment, t: float) -> int:
        idx = 0
        for i, w in enumerate(seg.words):
            if w["start"] <= t:
                idx = i
        return idx

    # ---- desenho ----------------------------------------------------------
    def _draw_cta(self, draw: ImageDraw.ImageDraw) -> None:
        """Desenha o CTA (uppercase, cor de destaque) acima da area de legenda."""
        size = max(48, int(self.base_fontsize * 0.62))
        font = self._font(size)
        txt = self.cta.upper()
        bbox = draw.textbbox((0, 0), txt, font=font, stroke_width=self.outline)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (self.frame_w - tw) / 2
        # Um pouco acima da baseline das legendas (sem colidir com a barra inferior)
        y = self.frame_h - self.margin_v - th - 220
        draw.text((x, y), txt, font=font, fill=self.highlight,
                  stroke_width=self.outline, stroke_fill=(0, 0, 0))

    def draw(self, frame_bgr: np.ndarray, t: float) -> np.ndarray:
        seg = None
        for s in self.segments:
            if s.start <= t < s.end:
                seg = s
                break

        show_cta = bool(self.cta) and t >= (self.total_dur - self.cta_tail)
        if seg is None and not show_cta:
            return frame_bgr

        img = Image.fromarray(frame_bgr[:, :, ::-1])  # BGR->RGB
        draw = ImageDraw.Draw(img)

        if seg is not None:
            active = self._active_index(seg, t) if self.preset == "word_pop" else -1
            tokens = []
            total_w = 0.0
            max_h = 0
            for i, w in enumerate(seg.words):
                size = seg.hi_size if i == active else seg.base_size
                color = self.highlight if i == active else self.primary
                font = self._font(size)
                txt = self._text(w["word"])
                bbox = draw.textbbox((0, 0), txt, font=font, stroke_width=self.outline)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                tokens.append((txt, font, color, tw))
                total_w += tw + _SPACE
                max_h = max(max_h, th)
            total_w -= _SPACE

            # Centralizado na safe box, deslocado p/ a esquerda (icones a direita)
            x = (self.frame_w - total_w) / 2 - self.side_bias
            y = self.frame_h - self.margin_v - max_h
            for txt, font, color, tw in tokens:
                draw.text((x, y), txt, font=font, fill=color,
                          stroke_width=self.outline, stroke_fill=(0, 0, 0))
                x += tw + _SPACE

        if show_cta:
            self._draw_cta(draw)

        return np.asarray(img)[:, :, ::-1]  # RGB->BGR
