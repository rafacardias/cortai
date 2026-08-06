"""Traducao dos cortes para PT-BR (modo caption_mode='pt' em audio estrangeiro).

Estrategia: transcreve no idioma original (com timestamps reais), depois o Claude
traduz cada segmento para PT-BR. Como as palavras traduzidas nao mapeiam 1:1 com
as originais, redistribuimos as palavras PT uniformemente dentro da janela de
tempo [start,end] de cada segmento original. O sync fica APROXIMADO (por
segmento, nao por palavra) — suficiente para legenda, e honesto sobre o limite.

Se o idioma detectado ja for PT, apenas copia (nada a traduzir).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

from pipeline.config import job_dir, load_config
from pipeline.curate import _extract_json  # reusa extrator tolerante de JSON


class TranslateError(RuntimeError):
    pass


TRANSLATE_PROMPT = """Traduza para portugues brasileiro (PT-BR) natural e coloquial
cada uma das falas abaixo. Mantenha o tom de quem fala em video informal.

Responda APENAS com um array JSON de strings, na MESMA ordem e com a MESMA
quantidade de itens ({n} itens). Sem markdown, sem texto fora do JSON.

FALAS (JSON):
{texts}
"""


def _call_claude(prompt: str) -> str:
    cfg = load_config()["curate"]
    claude = shutil.which("claude")
    if not claude:
        raise TranslateError("claude CLI nao encontrado")
    cmd = [claude, "-p", prompt, "--output-format", "json", "--max-turns", "1"]
    last = ""
    for attempt in range(cfg["max_retries"]):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            return json.loads(proc.stdout).get("result", proc.stdout)
        last = proc.stderr[-300:]
        time.sleep(cfg["backoff_base"] ** (attempt + 1))
    raise TranslateError(f"claude -p (traducao) falhou: {last}")


def _redistribute(seg: dict, pt_text: str) -> dict:
    """Cria palavras PT com timestamps distribuidos uniformemente no segmento."""
    tokens = pt_text.split()
    start, end = seg["start"], seg["end"]
    span = max(0.05, end - start)
    n = max(1, len(tokens))
    step = span / n
    words = []
    for i, tok in enumerate(tokens):
        ws = round(start + i * step, 3)
        we = round(start + (i + 1) * step, 3)
        words.append({"word": tok, "start": ws, "end": we})
    return {"start": start, "end": end, "text": pt_text, "words": words}


def translate(job_id: str, chunk: int = 80) -> list[dict]:
    """Gera transcript_pt.json a partir de transcript.json. Retorna os segmentos PT."""
    out_dir = job_dir(job_id)
    segs = json.loads((out_dir / "transcript.json").read_text(encoding="utf-8"))
    lang_path = out_dir / "lang.txt"
    lang = lang_path.read_text(encoding="utf-8").strip() if lang_path.exists() else "??"

    if lang == "pt":
        # Ja e portugues — nada a traduzir
        (out_dir / "transcript_pt.json").write_text(
            json.dumps(segs, ensure_ascii=False, indent=2), encoding="utf-8")
        return segs

    # Traduz em lotes (mantem cada resposta gerenciavel)
    translations: list[str] = []
    for i in range(0, len(segs), chunk):
        batch = [s["text"] for s in segs[i:i + chunk]]
        prompt = TRANSLATE_PROMPT.format(n=len(batch),
                                         texts=json.dumps(batch, ensure_ascii=False))
        result = _extract_json(_call_claude(prompt))
        # Se o tamanho divergir, completa com o original para nao quebrar o alinhamento
        if len(result) != len(batch):
            result = (result + batch)[:len(batch)]
        translations.extend(str(t) for t in result)

    pt_segs = [_redistribute(seg, translations[idx] if idx < len(translations) else seg["text"])
               for idx, seg in enumerate(segs)]
    (out_dir / "transcript_pt.json").write_text(
        json.dumps(pt_segs, ensure_ascii=False, indent=2), encoding="utf-8")
    return pt_segs


if __name__ == "__main__":
    import sys
    jid = sys.argv[1]
    segs = translate(jid)
    print(f"{len(segs)} segmentos traduzidos -> transcript_pt.json")
