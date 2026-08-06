"""F3 — Curadoria: transcript.json -> cuts.json via Claude (o "cerebro").

Modos (config curate.mode):
- cli:    `claude -p` headless (usa sua assinatura, $0 marginal). 1 chamada/video.
- api:    Anthropic API + Haiku (previsivel, sem rate limit CLI; precisa key).
- manual: nao chama nada; deixa o job aguardando voce escrever cuts.json.

Robustez: retry com backoff exponencial em falha/429. Bordas dos cortes sao
"snapadas" para inicio/fim de palavra (usando word-timestamps) para nunca
cortar no meio de uma palavra.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from pipeline.config import job_dir, load_config


class CurateError(RuntimeError):
    pass


class AwaitingManualCuration(Exception):
    """Sinaliza ao worker que o job deve pausar aguardando curadoria manual."""


RUBRICA = """Voce e um editor especialista em cortes virais para Reels/TikTok/Shorts.
Recebe a transcricao de um video (em portugues) com timestamps por segmento.
Selecione os {num_cuts} MELHORES trechos para virar cortes verticais curtos.

Cada corte DEVE:
- Ser autossuficiente: ter GANCHO nos primeiros 3s, DESENVOLVIMENTO e DESFECHO/punchline.
- Durar entre {min_s} e {max_s} segundos.
- Comecar no inicio de uma frase e terminar em pausa natural (nunca no meio de ideia).
- Ter alto potencial de engajamento para o publico brasileiro.

Atribua uma NOTA 0-100 de potencial viral, ponderando: forca do gancho,
carga emocional/curiosidade, clareza, "quotabilidade", ritmo e fit com PT-BR.

Responda APENAS com um array JSON valido (sem markdown, sem texto fora do JSON):
[
  {{"start": <segundos>, "end": <segundos>, "score": <0-100>,
    "titulo": "<titulo chamativo curto>",
    "justificativa": "<1 frase: por que viraliza>",
    "hashtags": ["#tag1", "#tag2", "#tag3"]}}
]

TRANSCRICAO:
{transcript}
"""


RUBRICA_ROTEIRO = """Voce e um ROTEIRISTA-EDITOR de conteudo viral para Reels/TikTok/Shorts.
Recebe a transcricao COMPLETA de um video (com timestamps por segmento).

Sua tarefa NAO e cortar o melhor trecho contiguo. E COMPOR ate {max_montages}
roteiros NOVOS, reordenando falas do PROPRIO video SEM se prender a cronologia:
voce escolhe trechos espalhados pelo video e os costura numa sequencia nova que
conta uma historia coesa (inicio-meio-fim) com angulo/apelo proprio.

Cada roteiro (montagem) DEVE:
- Ter GANCHO forte no primeiro trecho, DESENVOLVIMENTO no meio e DESFECHO/CTA no fim.
- Ser composto por 1 a {max_pieces} trechos (start,end), cada um comecando/terminando
  em fronteira de frase (nunca no meio de uma ideia).
- Somar entre {min_s} e {max_s} segundos no total.
- Fazer sentido SOZINHO, como se fosse gravado assim de proposito.
- Trazer algo distinto do video original (angulo, promessa, CTA), nao so um resumo.

REGRA DE OURO: qualidade acima de quantidade. Se o video NAO permite compor nenhuma
narrativa nova que fique boa, retorne um array VAZIO []. Zero e a resposta CERTA
quando nada fica coeso — nunca invente montagens fracas so para preencher.

Atribua uma NOTA 0-100 de coerencia + potencial viral. So proponha montagens
que voce daria nota >= {min_score}.

Responda APENAS com um array JSON valido (sem markdown, sem texto fora do JSON):
[
  {{"score": <0-100>,
    "titulo": "<titulo chamativo curto>",
    "justificativa": "<1 frase: por que essa narrativa nova funciona>",
    "hashtags": ["#tag1", "#tag2", "#tag3"],
    "cta": "<chamada a acao curta para card final, ou string vazia>",
    "pieces": [{{"start": <segundos>, "end": <segundos>}}, ...]}}
]

TRANSCRICAO:
{transcript}
"""


def _format_transcript(segments: list[dict]) -> str:
    lines = []
    for seg in segments:
        lines.append(f"[{seg['start']:.1f}-{seg['end']:.1f}] {seg['text']}")
    return "\n".join(lines)


def _build_prompt(segments: list[dict], num_cuts: int | None = None) -> str:
    cfg = load_config()["curate"]
    return RUBRICA.format(
        num_cuts=num_cuts or cfg["num_cuts"],
        min_s=cfg["min_clip_seconds"],
        max_s=cfg["max_clip_seconds"],
        transcript=_format_transcript(segments),
    )


def _extract_json(text: str) -> list[dict]:
    """Extrai o array JSON da resposta, tolerando cercas markdown/ruido."""
    text = text.strip()
    # Remove cercas ```json ... ```
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    # Pega do primeiro '[' ao ultimo ']'
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise CurateError(f"resposta sem array JSON:\n{text[:500]}")
    return json.loads(text[start:end + 1])


def _curate_cli(prompt: str) -> list[dict]:
    """Chama `claude -p` com retry/backoff. Retorna lista de cortes."""
    cfg = load_config()["curate"]
    claude = shutil.which("claude")
    if not claude:
        raise CurateError("claude CLI nao encontrado no PATH")

    cmd = [claude, "-p", prompt, "--output-format", "json", "--max-turns", "1"]
    if cfg.get("cli_model"):
        cmd += ["--model", cfg["cli_model"]]

    last_err = ""
    for attempt in range(cfg["max_retries"]):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            wrapper = json.loads(proc.stdout)
            # `claude -p --output-format json` embrulha a resposta em .result
            result_text = wrapper.get("result", proc.stdout)
            return _extract_json(result_text)
        last_err = proc.stderr[-500:]
        # Backoff exponencial (2,4,8,16...) — cobre 429/limites transitorios
        time.sleep(cfg["backoff_base"] ** (attempt + 1))
    raise CurateError(f"claude -p falhou apos {cfg['max_retries']} tentativas: {last_err}")


def _curate_api(prompt: str) -> list[dict]:
    """Chama a Anthropic API (Haiku) com retry/backoff."""
    import anthropic  # import tardio

    cfg = load_config()["curate"]
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise CurateError("CURATION_MODE=api mas ANTHROPIC_API_KEY nao esta definida")
    client = anthropic.Anthropic(api_key=key)

    last_err = ""
    for attempt in range(cfg["max_retries"]):
        try:
            msg = client.messages.create(
                model=cfg["api_model"],
                max_tokens=2000,
                messages=[{"role": "user", "content": prompt}],
            )
            return _extract_json(msg.content[0].text)
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            time.sleep(cfg["backoff_base"] ** (attempt + 1))
    raise CurateError(f"API falhou apos {cfg['max_retries']} tentativas: {last_err}")


def _all_words(segments: list[dict]) -> list[dict]:
    words = []
    for seg in segments:
        words.extend(seg.get("words", []))
    return words


def _snap_boundaries(cut: dict, words: list[dict]) -> dict:
    """Ajusta start/end para o inicio/fim de palavra mais proximo."""
    if not words:
        return cut
    starts = [w["start"] for w in words]
    ends = [w["end"] for w in words]
    cut["start"] = min(starts, key=lambda s: abs(s - cut["start"]))
    cut["end"] = min(ends, key=lambda e: abs(e - cut["end"]))
    return cut


def curate(job_id: str, num_cuts: int | None = None) -> list[dict]:
    """Ponto de entrada da F3. Persiste e retorna cuts.json."""
    cfg = load_config()["curate"]
    out_dir = job_dir(job_id)
    transcript_path = out_dir / "transcript.json"
    if not transcript_path.exists():
        raise CurateError("transcript.json nao encontrado (rode a transcricao antes)")
    segments = json.loads(transcript_path.read_text(encoding="utf-8"))

    mode = cfg["mode"]
    if mode == "manual":
        # Escreve um template para preenchimento manual e sinaliza pausa.
        cuts_path = out_dir / "cuts.json"
        if not cuts_path.exists():
            cuts_path.write_text("[]", encoding="utf-8")
        raise AwaitingManualCuration()

    prompt = _build_prompt(segments, num_cuts)
    cuts = _curate_cli(prompt) if mode == "cli" else _curate_api(prompt)

    # Sanitiza + snap de bordas
    words = _all_words(segments)
    clean: list[dict] = []
    for cut in cuts:
        try:
            cut["start"] = float(cut["start"])
            cut["end"] = float(cut["end"])
            cut["score"] = int(cut.get("score", 0))
        except (KeyError, ValueError, TypeError):
            continue
        if cut["end"] <= cut["start"]:
            continue
        clean.append(_snap_boundaries(cut, words))

    clean.sort(key=lambda c: c["score"], reverse=True)
    (out_dir / "cuts.json").write_text(
        json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return clean


def _build_montage_prompt(segments: list[dict]) -> str:
    m = load_config()["curate"]["montage"]
    return RUBRICA_ROTEIRO.format(
        max_montages=m["max_montages"],
        max_pieces=m["max_pieces"],
        min_s=m["min_total_seconds"],
        max_s=m["max_total_seconds"],
        min_score=m["min_score"],
        transcript=_format_transcript(segments),
    )


def _sanitize_montage(mont: dict, words: list[dict], mcfg: dict) -> dict | None:
    """Valida uma montagem: snap por piece, checa duracao total e score.

    Retorna a montagem limpa, ou None se deve ser descartada (incoerente/curta/
    longa/sem trechos). Zero montagens validas e resultado aceitavel.
    """
    raw_pieces = mont.get("pieces") or []
    pieces: list[dict] = []
    total = 0.0
    for p in raw_pieces[: mcfg["max_pieces"]]:
        try:
            piece = {"start": float(p["start"]), "end": float(p["end"])}
        except (KeyError, ValueError, TypeError):
            continue
        if piece["end"] <= piece["start"]:
            continue
        _snap_boundaries(piece, words)  # alinha bordas a palavra mais proxima
        if piece["end"] <= piece["start"]:
            continue
        pieces.append(piece)
        total += piece["end"] - piece["start"]

    if not pieces:
        return None
    if total < mcfg["min_total_seconds"] or total > mcfg["max_total_seconds"]:
        return None

    try:
        score = int(mont.get("score", 0))
    except (ValueError, TypeError):
        score = 0
    if score < mcfg["min_score"]:
        return None

    return {
        "score": score,
        "titulo": mont.get("titulo", ""),
        "justificativa": mont.get("justificativa", ""),
        "hashtags": mont.get("hashtags", []),
        "cta": (mont.get("cta") or "").strip(),
        "pieces": pieces,
    }


REVISE_CUT = """Voce e um editor de cortes virais. Abaixo esta a transcricao COMPLETA
de um video (timestamps por segmento) e um corte JA existente que o usuario quer AJUSTAR.

CORTE ATUAL: inicio={start:.1f}s, fim={end:.1f}s, titulo="{titulo}".
PEDIDO DO USUARIO: "{user_prompt}"

Ajuste o corte conforme o pedido. Regras:
- Comece no inicio de uma frase e termine em pausa natural (nunca no meio de ideia).
- Duracao entre {min_s} e {max_s} segundos.
- Mantenha coerencia (gancho-desenvolvimento-desfecho).

Responda APENAS com um array JSON com UM objeto (sem markdown, sem texto fora):
[{{"start": <s>, "end": <s>, "titulo": "<titulo atualizado ou o mesmo>"}}]

TRANSCRICAO:
{transcript}
"""

REVISE_MONTAGE = """Voce e um roteirista-editor. Abaixo esta a transcricao COMPLETA de um
video e uma MONTAGEM ja existente (trechos NAO-contiguos costurados) que o usuario quer AJUSTAR.

MONTAGEM ATUAL: titulo="{titulo}", trechos={pieces}.
PEDIDO DO USUARIO: "{user_prompt}"

Ajuste os trechos conforme o pedido (pode adicionar, remover, encurtar ou reordenar).
Regras:
- Cada trecho comeca/termina em fronteira de frase.
- 1 a {max_pieces} trechos; duracao total entre {min_s} e {max_s} segundos.
- Mantenha uma narrativa coesa (inicio-meio-fim).

Responda APENAS com um array JSON com UM objeto (sem markdown, sem texto fora):
[{{"titulo": "<titulo>", "cta": "<cta ou vazio>", "pieces": [{{"start": <s>, "end": <s>}}, ...]}}]

TRANSCRICAO:
{transcript}
"""


def _load_entries(job_id: str, kind: str) -> tuple[list[dict], str]:
    out_dir = job_dir(job_id)
    name = "montages.json" if kind == "montage" else "cuts.json"
    path = out_dir / name
    if not path.exists():
        raise CurateError(f"{name} nao encontrado")
    return json.loads(path.read_text(encoding="utf-8")), name


def revise_clip(job_id: str, kind: str, index: int, user_prompt: str) -> dict:
    """Revisa UM corte/montagem via Claude conforme instrucao em linguagem natural.

    Reusa o mesmo backend (cli/api) da curadoria. Atualiza a entrada em
    cuts.json/montages.json preservando campos nao afetados (score, hashtags,
    caption_overrides). Levanta CurateError se a revisao ficar invalida.
    """
    cfg = load_config()["curate"]
    out_dir = job_dir(job_id)
    segments = json.loads((out_dir / "transcript.json").read_text(encoding="utf-8"))
    words = _all_words(segments)

    entries, name = _load_entries(job_id, kind)
    if index < 0 or index >= len(entries):
        raise CurateError(f"indice {index} fora de {name}")
    entry = entries[index]

    if kind == "montage":
        prompt = REVISE_MONTAGE.format(
            titulo=entry.get("titulo", ""),
            pieces=[(round(p["start"], 1), round(p["end"], 1)) for p in entry["pieces"]],
            user_prompt=user_prompt,
            max_pieces=cfg["montage"]["max_pieces"],
            min_s=cfg["montage"]["min_total_seconds"],
            max_s=cfg["montage"]["max_total_seconds"],
            transcript=_format_transcript(segments),
        )
    else:
        prompt = REVISE_CUT.format(
            start=float(entry["start"]), end=float(entry["end"]),
            titulo=entry.get("titulo", ""), user_prompt=user_prompt,
            min_s=cfg["min_clip_seconds"], max_s=cfg["max_clip_seconds"],
            transcript=_format_transcript(segments),
        )

    raw = _curate_cli(prompt) if cfg["mode"] == "cli" else _curate_api(prompt)
    if not raw:
        raise CurateError("revisao retornou vazio")
    rev = raw[0]

    if kind == "montage":
        merged = {"score": entry.get("score", 0), "titulo": rev.get("titulo", entry.get("titulo", "")),
                  "hashtags": entry.get("hashtags", []), "cta": rev.get("cta", entry.get("cta", "")),
                  "pieces": rev.get("pieces", [])}
        san = _sanitize_montage(merged, words, cfg["montage"])
        if san is None:
            raise CurateError("revisao da montagem ficou invalida (duracao/trechos)")
        entry.update({"titulo": san["titulo"], "cta": san["cta"], "pieces": san["pieces"]})
    else:
        try:
            start, end = float(rev["start"]), float(rev["end"])
        except (KeyError, ValueError, TypeError) as exc:
            raise CurateError(f"revisao sem start/end validos: {rev}") from exc
        cut = _snap_boundaries({"start": start, "end": end}, words)
        if cut["end"] <= cut["start"]:
            raise CurateError("revisao gerou corte vazio")
        entry.update({"start": cut["start"], "end": cut["end"],
                      "titulo": rev.get("titulo", entry.get("titulo", ""))})

    (out_dir / name).write_text(
        json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return entry


def curate_montages(job_id: str) -> list[dict]:
    """Modo Roteiro: compoe 0-N montagens NAO-lineares. Persiste montages.json.

    Aditivo aos cortes lineares. Reusa o mesmo backend (cli/api) da curadoria.
    Retorna lista possivelmente vazia (zero e resultado valido, nao erro).
    """
    cfg = load_config()["curate"]
    mcfg = cfg["montage"]
    out_dir = job_dir(job_id)
    transcript_path = out_dir / "transcript.json"
    if not transcript_path.exists():
        raise CurateError("transcript.json nao encontrado (rode a transcricao antes)")
    segments = json.loads(transcript_path.read_text(encoding="utf-8"))

    mode = cfg["mode"]
    if mode == "manual":
        # Sem cerebro automatico: nao gera montagens (fica so o fluxo linear).
        (out_dir / "montages.json").write_text("[]", encoding="utf-8")
        return []

    prompt = _build_montage_prompt(segments)
    raw = _curate_cli(prompt) if mode == "cli" else _curate_api(prompt)

    words = _all_words(segments)
    clean: list[dict] = []
    for mont in raw:
        san = _sanitize_montage(mont, words, mcfg)
        if san is not None:
            clean.append(san)

    clean.sort(key=lambda m: m["score"], reverse=True)
    clean = clean[: mcfg["max_montages"]]
    (out_dir / "montages.json").write_text(
        json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return clean


if __name__ == "__main__":
    import sys
    jid = sys.argv[1] if len(sys.argv) > 1 else "test"
    cuts = curate(jid)
    print(json.dumps(cuts, indent=2, ensure_ascii=False))
