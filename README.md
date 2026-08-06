# cortai — cortes verticais virais, 100% local

Pega um link do YouTube ou um upload e gera **cortes verticais 9:16** com
**legendas PT-BR** (estilo viral), enquadramento que segue o sujeito, e uma
**nota de potencial viral** por corte. Sem custo recorrente. Roda em `localhost`.

Motor: **ffmpeg** (corte/encode HW) · **Whisper/MLX** (transcrição) ·
**Claude Code** como cérebro da curadoria (`claude -p`, $0 marginal) ·
**OpenCV+Pillow** (reframe + legendas).

## Por que existe

Ferramentas como Opus Clip, Submagic e VDClip resolvem o mesmo problema, mas
como SaaS pago recorrente e com o vídeo saindo da sua máquina. O cortai nasceu
como alternativa 100% local: mesmo pipeline (transcrever → escolher os
melhores trechos → legendar → reenquadrar → renderizar), zero custo mensal, e
usando o Claude Code CLI (via `claude -p`, dentro da assinatura já paga) como
o "cérebro" que decide o que é corte bom — em vez de um modelo próprio
treinado do zero.

### Destaques técnicos
- **Curadoria por LLM com 3 modos de custo**: `cli` (usa a assinatura do Claude
  Code, $0 marginal), `api` (Anthropic API + Haiku, previsível e sem rate
  limit do CLI) ou `manual` (edição direta do JSON) — trade-off custo vs.
  controle explícito, configurável por job.
- **Fila serial com estado em SQLite**: um job por vez, resumível, sem
  dependência de infra externa (fila, broker, banco gerenciado).
- **Reframe adaptativo por conteúdo**: detecção de rosto (YuNet+CSRT) para
  talking-heads, detecção de movimento para conteúdo sem rosto em foco (ex.:
  tatuagem), ou enquadramento central como fallback — três estratégias, uma
  decisão automática.
- **Legendas sem libass**: o build local do ffmpeg não tem `libass`, então as
  legendas são desenhadas frame a frame via Pillow — contorna a limitação do
  ambiente em vez de depender de recompilar ffmpeg.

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

### Modo Roteiro (montagem não-linear)

Além dos cortes lineares (um trecho contíguo → um clipe), o pipeline suporta
um modo aditivo em que a IA **remonta trechos não-contíguos do mesmo vídeo
numa narrativa nova** — por exemplo, juntar a introdução de um problema no
minuto 2 com a resolução no minuto 18, cortando o meio que não agrega.

- Ativa/desativa por job (`config.yaml: montage.enabled`, sobrescrito pela UI).
- Até `max_montages` roteiros por vídeo, cada um com piso de coerência/potencial
  viral (`min_score`) — abaixo disso a montagem é descartada, e "zero
  montagens" é um resultado válido, não um erro.
- Duração e nº de trechos costurados por montagem são limitados
  (`min/max_total_seconds`, `max_pieces`) para manter o resultado editável.
- Corte de áudio na emenda é duro por padrão (`audio_crossfade_ms: 0`, robusto
  a qualquer conteúdo); crossfade é opcional para suavizar.

É o mesmo LLM da curadoria linear decidindo — a diferença é que aqui ele
recebe a transcrição inteira e tem liberdade para escolher uma ordem diferente
da timeline original, respeitando os limites de coerência e duração.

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
