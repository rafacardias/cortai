"""F5 — Reframe: rastreia o "sujeito" quadro a quadro para guiar o crop 9:16.

Cadeia de estrategia (por frame):
1. Rosto: YuNet detecta -> tracker CSRT segue -> re-detecta periodicamente.
2. ROI de acao (sem rosto: tatuagem/desenho): centroide do maior movimento
   (frame-diff). Cobre o caso de "mao tatuando" onde nao ha rosto.
3. Fallback: centro do frame.
Tudo suavizado por EMA (anti-tremor). O render (F6) consome o centro por frame.

O modelo YuNet (.onnx) e baixado sob demanda para models/ na primeira execucao.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from pipeline.config import ROOT, load_config

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_PATH = ROOT / "models" / "face_detection_yunet_2023mar.onnx"


def _ensure_yunet() -> Path:
    if not YUNET_PATH.exists():
        YUNET_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
    return YUNET_PATH


class SubjectTracker:
    """Rastreador com fallback em cadeia. Uso: instanciar por corte e chamar
    update(frame) sequencialmente; retorna (cx, cy) suavizado em pixels."""

    def __init__(self) -> None:
        cfg = load_config()["reframe"]
        self.alpha = cfg["smoothing_alpha"]
        self.redetect_every = cfg["face_redetect_every"]
        self.blur = cfg["motion_roi_blur"] | 1  # garante impar
        self.heatmap_decay = cfg["heatmap_decay"]
        self.downscale = cfg["motion_downscale"]
        self.deadzone = cfg["deadzone_px"]
        self.follow = cfg["follow"]
        self.detector = cv2.FaceDetectorYN.create(
            str(_ensure_yunet()), "", (320, 320), 0.7, 0.3, 5000
        )
        self.tracker: cv2.Tracker | None = None
        self.since_detect = 0
        self.ema: tuple[float, float] | None = None
        self.out: tuple[float, float] | None = None   # centro final (com deadzone)
        self.prev_small: np.ndarray | None = None
        self.accum: np.ndarray | None = None          # heatmap de movimento acumulado

    def reset(self) -> None:
        """Chamar em corte de cena para nao arrastar o tracking entre planos."""
        self.tracker = None
        self.since_detect = 0
        self.prev_small = None
        self.accum = None

    def _detect_face(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        if faces is None or len(faces) == 0:
            return None
        face = max(faces, key=lambda f: f[2] * f[3])  # maior area
        return tuple(float(v) for v in face[:4])  # (x, y, w, h)

    def _motion_center(self, gray: np.ndarray):
        """Centro da REGIAO DE TRABALHO via heatmap acumulado.

        Em vez do centroide do frame-diff instantaneo (que persegue a ponta da
        agulha/lapis e treme), acumulamos o movimento num mapa que decai devagar.
        O centroide desse mapa fica sobre a area onde o trabalho se concentra —
        estavel, focado no objeto sendo desenhado, nao na ponta em movimento.
        """
        h, w = gray.shape
        ds = self.downscale
        small = cv2.resize(gray, (w // ds, h // ds))
        if self.prev_small is None:
            self.prev_small = small
            return None
        diff = cv2.absdiff(self.prev_small, small).astype(np.float32)
        self.prev_small = small
        if self.accum is None:
            self.accum = np.zeros_like(diff)
        # Acumula com decaimento: memoria da regiao de atividade ao longo do tempo
        self.accum = self.accum * self.heatmap_decay + diff
        total = float(self.accum.sum())
        if total < 1e3:  # movimento insignificante
            return None
        ys, xs = np.indices(self.accum.shape)
        cx = float((xs * self.accum).sum()) / total * ds
        cy = float((ys * self.accum).sum()) / total * ds
        return (cx, cy)

    def update(self, frame: np.ndarray) -> tuple[float, float]:
        h, w = frame.shape[:2]
        gray = cv2.GaussianBlur(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (self.blur, self.blur), 0
        )
        raw: tuple[float, float] | None = None

        # 1) Tracker CSRT ativo (segue rosto detectado antes)
        if self.tracker is not None and self.since_detect < self.redetect_every:
            ok, box = self.tracker.update(frame)
            self.since_detect += 1
            if ok:
                x, y, bw, bh = box
                raw = (x + bw / 2, y + bh / 2)
            else:
                self.tracker = None

        # 2) (Re)deteccao de rosto
        if raw is None:
            face = self._detect_face(frame)
            if face is not None:
                x, y, fw, fh = face
                self.tracker = cv2.TrackerCSRT_create()
                self.tracker.init(frame, (int(x), int(y), int(fw), int(fh)))
                self.since_detect = 0
                raw = (x + fw / 2, y + fh / 2)

        # 3) ROI de movimento (conteudo sem rosto)
        if raw is None:
            raw = self._motion_center(gray)

        # 4) Fallback: ultimo centro conhecido ou centro do frame
        if raw is None:
            raw = self.ema if self.ema is not None else (w / 2, h / 2)

        # Suavizacao EMA (inercia)
        if self.ema is None:
            self.ema = raw
        else:
            a = self.alpha
            self.ema = (a * raw[0] + (1 - a) * self.ema[0],
                        a * raw[1] + (1 - a) * self.ema[1])

        # Deadzone: so reenquadra quando o alvo sai de uma zona ao redor do centro
        # atual. Isso trava o micro-tremor — a camera fica "presa" no objeto e so
        # desliza quando ha deslocamento real e sustentado.
        if self.out is None:
            self.out = self.ema
        else:
            dx = self.ema[0] - self.out[0]
            dy = self.ema[1] - self.out[1]
            dist = (dx * dx + dy * dy) ** 0.5
            if dist > self.deadzone:
                self.out = (self.out[0] + dx * self.follow,
                            self.out[1] + dy * self.follow)
        return self.out


def crop_window(cx: float, cy: float, src_w: int, src_h: int,
                tgt_w: int, tgt_h: int) -> tuple[int, int, int, int]:
    """Calcula a janela de crop 9:16 (maximizada) centrada em (cx,cy), com clamp.
    Retorna (x, y, w, h) inteiros na resolucao da fonte."""
    target_aspect = tgt_w / tgt_h  # 0.5625
    src_aspect = src_w / src_h
    if src_aspect > target_aspect:
        # Fonte "larga" (paisagem): altura cheia, largura movel no eixo X
        cw = int(round(src_h * target_aspect))
        ch = src_h
        x = int(round(cx - cw / 2))
        x = max(0, min(x, src_w - cw))
        y = 0
    else:
        # Fonte "alta" (retrato): largura cheia, altura movel no eixo Y
        cw = src_w
        ch = int(round(src_w / target_aspect))
        y = int(round(cy - ch / 2))
        y = max(0, min(y, src_h - ch))
        x = 0
    return x, y, cw, ch
