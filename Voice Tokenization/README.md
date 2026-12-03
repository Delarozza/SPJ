# Slovak Voice RAG (`voice_rag.py`)

A command-line pipeline that builds a searchable knowledge base from Slovak speech recordings (FLEURS Parquet dataset) using Whisper ASR, indexes the transcripts with the [previous RAG pipeline](../RAG/README.md), and answers both text and spoken (`.wav`) questions.

---

## Overview

`voice_rag.py` reuses the `TextChunker`, `EmbeddingEngine`, `ChunkRetriever`, and `RAGPipeline` modules from [`../RAG/`](../RAG/) and extends them with Slovak speech-to-text via Hugging Face `transformers`:

1. **Build (`build`)**:
   - Reads `audio` and `raw_transcription` columns from a FLEURS Slovak `.parquet` file (up to `--limit`, default `30`).
   - Normalizes PCM WAV audio, mixes stereo to mono, resamples to `16 kHz` (`scipy.signal.resample_poly`), and transcribes in Slovak using `kinit/whisper-base-sk` (`chunk_length_s=25`).
   - Computes ASR evaluation metrics (`wer`, `cer`, `exact_match`, `normalized_exact_match`) with NFC + casefold + punctuation-stripped normalization and saves `transcripts.json` and `asr_metrics.json`.
   - Chunks both Whisper transcripts and reference texts (`chunk_size=150`, `chunk_overlap=30`) and computes embeddings saved as `transcript.json` / `transcript.npz` and `reference.json` / `reference.npz`.

2. **Query (`ask`)**:
   - Accepts either a text question (`--text`) or a spoken question (`--wav`, transcribed by Whisper).
   - Retrieves top-k chunks (`--top-k`, default `3`) from the `whisper` collection and generates a grounded Slovak answer via Ollama (`qwen2.5:1.5b` by default) or Hugging Face `transformers` (`Qwen/Qwen2.5-1.5B-Instruct`).
   - Optionally compares answers across `whisper`, `previous` (baseline text collection), `reference`, and `previous_plus_whisper` (concatenated index) when `--baseline-chunks` and `--baseline-embeddings` are both provided.

---

## Project Structure

| Path | Description |
| :--- | :--- |
| [`voice_rag.py`](./voice_rag.py) | Main CLI script with `build` and `ask` subcommands. |
| [`audio_collection/`](./audio_collection/) | Generated index, ASR outputs, sample `.wav` query, and saved JSON reports. |
| [`audio_collection/asr_metrics.json`](./audio_collection/asr_metrics.json) | ASR evaluation metrics for the built collection (`30` recordings: WER `0.1246`, CER `0.0393`, normalized exact match `0.2333`). |
| [`audio_collection/transcripts.json`](./audio_collection/transcripts.json) | Paired `id`, `reference`, and Whisper `transcript` records. |
| [`audio_collection/transcript.json`](./audio_collection/transcript.json) / `.npz` | Chunk metadata and embedding vectors for Whisper transcripts. |
| [`audio_collection/reference.json`](./audio_collection/reference.json) / `.npz` | Chunk metadata and embedding vectors for reference transcriptions. |
| [`../RAG/`](../RAG/) | Shared RAG components (`chunker.py`, `embeddings.py`, `retriever.py`, `rag_pipeline.py`). |

---

## Prerequisites

- Python 3.10+ with the shared virtual environment at [`../.venv`](../.venv)
- Required packages: `numpy`, `scipy`, `torch`, `transformers`, `pyarrow` (for `build`), plus dependencies of `../RAG/`
- Either:
  - **Ollama** running locally on `http://127.0.0.1:11434` with `qwen2.5:1.5b` pulled (`ollama pull qwen2.5:1.5b`), **or**
  - **`transformers` backend** (`--backend transformers`), which uses `Qwen/Qwen2.5-1.5B-Instruct` directly without an Ollama daemon

---

## Usage

Activate the shared virtual environment from this directory:

```bash
cd "Voice Tokenization"
source ../.venv/bin/activate
```

### 1. Ask a Question (`ask`)

`audio_collection/` is already built and ready to query.

**Using Ollama (default backend):**

Start Ollama in a separate terminal if it is not already running:

```bash
ollama serve
```

Then query with text or a `.wav` file:

```bash
# Text question
python3 voice_rag.py ask --text "Aké je hlavné náboženstvo v Moldavsku?"

# Voice question (transcribed via Whisper first)
python3 voice_rag.py ask --wav audio_collection/audio_2026-12-02_19-07-24.wav
```

**Using Hugging Face `transformers` (no Ollama needed):**

```bash
python3 voice_rag.py ask \
  --backend transformers \
  --wav audio_collection/audio_2026-12-02_19-07-24.wav
```

**Comparing against the baseline Wikipedia RAG collection:**

Provide both `--baseline-chunks` and `--baseline-embeddings` from [`../RAG/cache/`](../RAG/cache/) to evaluate `whisper`, `previous`, `reference`, and `previous_plus_whisper` side by side:

```bash
python3 voice_rag.py ask \
  --wav audio_collection/audio_2026-12-02_19-07-24.wav \
  --baseline-chunks ../RAG/cache/chunks_s300_cs150_co30.json \
  --baseline-embeddings ../RAG/cache/embeddings_s300_cs150_co30.npz \
  --report audio_collection/voice-demo.json
```

### 2. Rebuild the Audio Collection (`build`)

To transcribe a FLEURS Slovak Parquet file and regenerate `audio_collection/`:

```bash
python3 voice_rag.py build /path/to/fleurs_sk.parquet --limit 30
```

---

## CLI Reference

### Global Options (before subcommand)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--whisper` | `kinit/whisper-base-sk` | Hugging Face Whisper ASR model ID or local path. |
| `--output` | `audio_collection` | Directory for built collection files and lookup. |

### `build` Subcommand

| Argument / Flag | Default | Description |
| :--- | :--- | :--- |
| `parquet` | *(required)* | Path to input `.parquet` file with `audio` and `raw_transcription` columns. |
| `--limit` | `30` | Maximum number of recordings to transcribe (`>= 1`). |

### `ask` Subcommand

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--wav` | — | Path to input `.wav` question (mutually exclusive with `--text`, one required). |
| `--text` | — | Text question (mutually exclusive with `--wav`, one required). |
| `--top-k` | `3` | Number of retrieved chunks per collection (`>= 1`). |
| `--backend` | `ollama` | LLM backend (`ollama` or `transformers`). |
| `--model` | `qwen2.5:1.5b` (`ollama`) / `Qwen/Qwen2.5-1.5B-Instruct` (`transformers`) | Override LLM model name. |
| `--ollama-url` | `http://127.0.0.1:11434` | Ollama server base URL. |
| `--report` | `answer.json` | Output JSON path for the generated report. |
| `--baseline-chunks` | — | Path to baseline chunks JSON (must be paired with `--baseline-embeddings`). |
| `--baseline-embeddings` | — | Path to baseline embeddings `.npz` (must be paired with `--baseline-chunks`). |
