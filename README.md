# cortai — cortes verticais virais, 100% local

Pega um link do YouTube ou um upload e gera **cortes verticais 9:16** com
**legendas PT-BR** (estilo viral), enquadramento que segue o sujeito, e uma
**nota de potencial viral** por corte. Sem custo recorrente. Roda em `localhost`.

Motor: **ffmpeg** (corte/encode HW) · **Whisper/MLX** (transcrição) ·
**Claude Code** como cérebro da curadoria (`claude -p`, $0 marginal) ·
**OpenCV+Pillow** (reframe + legendas).

---

## Requisitos (já validados nesta máquina)

- macOS Apple Silicon (M1+), ffmpeg com `h264_videotoolbox`, yt-dlp, `claude` CLI logado.
- Python **3.12** (o pipeline roda num venv dedicado — o 3.14 do sistema não tem
  wheels estáveis do stack de ML).

## Setup (uma vez)

```bash
brew install python@3.12
cd ~/cortai
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

O modelo Whisper (~1.5GB) e o modelo de rosto YuNet baixam sozinhos no 1º uso.

## Rodar

```bash
./run.sh          # ou: .venv/bin/uvicorn app.main:app --port 8000
```

Abra **http://localhost:8000** → cole um link ou suba um vídeo → escolha estilo
de legenda + nicho + nº de cortes → **Gerar cortes**. Os clipes aparecem na fila
com nota, título e download.

---

## Como funciona (pipeline)

| # | Etapa | Arquivo | O que faz |
|---|-------|---------|-----------|
| 1 | Ingestão | `pipeline/ingest.py` | yt-dlp (anti-throttling) ou upload → `source.mp4` + `audio.wav` + cortes de cena |
| 2 | Transcrição | `pipeline/transcribe.py` | mlx-whisper `large-v3-turbo` → `transcript.json` (palavras c/ timestamp) |
| 3 | Curadoria | `pipeline/curate.py` | `claude -p` escolhe os melhores trechos + nota → `cuts.json` |
| 4 | Legendas | `pipeline/caption_render.py` | Desenha legendas (Pillow) na safe zone, 2 presets |
| 5 | Reframe | `pipeline/reframe.py` | YuNet+CSRT (rosto) / movimento (tatuagem, desenho) / central |
| 6 | Render | `pipeline/render.py` | Crop no OpenCV → ffmpeg `h264_videotoolbox` + áudio → `clips/*.mp4` |

Estado dos jobs em SQLite (`data/cortai.db`); artefatos em `data/jobs/{id}/`.
Fila serial (1 job por vez) — respeita o rate limit do cérebro.

## Configuração

Tudo em `config.yaml` (sem tocar em código): engine/modelo do Whisper, flags do
yt-dlp, nº de cortes, presets de legenda (fonte/cor/safe zone), suavização do
tracking, bitrate/codec do render, e `initial_prompt` por nicho (melhora termos
técnicos, ex.: tatuagem).

### Modos de curadoria (`curate.mode`)
- `cli` (padrão): `claude -p`, usa sua assinatura, $0 marginal. Precisa estar logado.
- `api`: Anthropic API + Haiku (`ANTHROPIC_API_KEY`). Previsível, sem rate limit do CLI, custa centavos/vídeo.
- `manual`: não chama nada; o job pausa em `awaiting_curation` e você edita
  `data/jobs/{id}/cuts.json` na mão, depois `POST /api/jobs/{id}/resume`.

## Testar por CLI (sem UI)

```bash
.venv/bin/python -m pipeline.ingest "<link>" meujob
.venv/bin/python -m pipeline.transcribe meujob tatuagem
.venv/bin/python -m pipeline.curate meujob
.venv/bin/python -m pipeline.render meujob word_pop
```

## Ressalvas honestas

- **"Viral" é heurístico**: a nota ranqueia e acelera produção; não garante
  viralização. Monetização depende de consistência, originalidade e nicho.
- **yt-dlp**: se o YouTube limitar/bloquear, ajuste `cookies_from_browser` no
  config (chrome/brave/firefox) — autentica como usuário real.
- **Transcrição é o gargalo**; vídeos longos levam minutos mesmo com MLX.
- **Legendas via Pillow** (não libass): o ffmpeg desta máquina foi compilado sem
  libass — desenhamos no frame, o que torna as legendas independentes do build.
