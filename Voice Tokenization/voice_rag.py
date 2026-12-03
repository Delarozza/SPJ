"""Build a Slovak audio collection and query it with the previous exercise's RAG."""
import argparse
import io
import json
from pathlib import Path
import sys
import unicodedata

import numpy as np

RAG_DIR = Path(__file__).resolve().parent.parent / "RAG"
sys.path.insert(0, str(RAG_DIR))

from chunker import TextChunk, TextChunker
from embeddings import EmbeddingEngine
from rag_pipeline import RAGPipeline
from retriever import ChunkRetriever


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def normalize(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(
        " " if unicodedata.category(char).startswith("P") else char for char in text
    ).split())


def edit_distance(reference, prediction):
    row = list(range(len(prediction) + 1))
    for index, expected in enumerate(reference, 1):
        next_row = [index]
        for column, actual in enumerate(prediction, 1):
            next_row.append(min(row[column] + 1, next_row[-1] + 1,
                                row[column - 1] + (actual != expected)))
        row = next_row
    return row[-1]


def metrics(records):
    pairs = [(normalize(row["reference"]), normalize(row["transcript"])) for row in records]
    return {
        "recordings": len(records),
        "wer": sum(edit_distance(r.split(), h.split()) for r, h in pairs)
        / sum(len(r.split()) for r, _ in pairs),
        "cer": sum(edit_distance(r, h) for r, h in pairs) / sum(len(r) for r, _ in pairs),
        "exact_match": sum(row["reference"] == row["transcript"] for row in records) / len(records),
        "normalized_exact_match": sum(r == h for r, h in pairs) / len(pairs),
    }


def whisper(model):
    import torch
    from transformers import pipeline

    return pipeline("automatic-speech-recognition", model=model,
                    device=0 if torch.cuda.is_available() else -1, chunk_length_s=25)


def transcribe(asr, pcm):
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from math import gcd

    rate, samples = wavfile.read(pcm)
    if samples.dtype.kind in "iu":
        info = np.iinfo(samples.dtype)
        offset = (int(info.max) + 1) // 2 if samples.dtype.kind == "u" else 0
        samples = (samples.astype(np.float32) - offset) / (offset or -int(info.min))
    else:
        samples = samples.astype(np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if not samples.size:
        raise ValueError("Empty WAV recording")
    if not np.any(samples):
        return ""
    if rate != 16000:
        divisor = gcd(rate, 16000)
        samples = resample_poly(samples, 16000 // divisor, rate // divisor)
    result = asr(samples.astype(np.float32), generate_kwargs={"language": "slovak", "task": "transcribe"})
    return result["text"].strip()


def build(args):
    from itertools import islice
    from pyarrow.parquet import ParquetFile

    args.output.mkdir(parents=True, exist_ok=True)
    asr = whisper(args.whisper)
    parquet = ParquetFile(args.parquet)
    batches = parquet.iter_batches(batch_size=min(args.limit, 16), columns=["audio", "raw_transcription"])
    rows = (row for batch in batches for row in batch.to_pylist())
    records = []
    for index, row in enumerate(islice(rows, args.limit), 1):
        audio = row["audio"]
        records.append({
            "id": f"fleurs-sk-{index:04d}-{Path(audio['path']).stem}",
            "reference": row["raw_transcription"],
            "transcript": transcribe(asr, io.BytesIO(audio["bytes"])),
        })
        print(f"Transcribed {index}/{args.limit}", flush=True)
    if not records:
        raise ValueError("The Parquet file contains no recordings")
    write_json(args.output / "transcripts.json", records)
    report = metrics(records)
    write_json(args.output / "asr_metrics.json", report)
    print(json.dumps(report, indent=2))

    engine = EmbeddingEngine()
    for name in ("transcript", "reference"):
        chunker = TextChunker(chunk_size=150, chunk_overlap=30)
        chunks = [
            chunk for row in records
            for chunk in chunker.chunk_document(row["id"], row["id"], row[name])
        ]
        if not chunks:
            raise ValueError(f"No nonempty {name} chunks")
        vectors = engine.embed_texts([chunk.text for chunk in chunks])
        temporary = args.output / f"{name}.tmp.npz"
        np.savez_compressed(temporary, embeddings=vectors)
        temporary.replace(args.output / f"{name}.npz")
        write_json(args.output / f"{name}.json", [chunk.to_dict() for chunk in chunks])


def answer(args):
    question = args.text or transcribe(whisper(args.whisper), args.wav)
    if not question or not question.strip():
        raise ValueError("Question transcription is empty")
    engine = EmbeddingEngine()
    default_model = "qwen2.5:1.5b" if args.backend == "ollama" else "Qwen/Qwen2.5-1.5B-Instruct"
    rag = RAGPipeline(model_name=args.model or default_model, backend=args.backend, ollama_url=args.ollama_url,
                      temperature=0)
    collections = {"whisper": (args.output / "transcript.json", args.output / "transcript.npz")}
    if args.baseline_chunks:
        collections["previous"] = (args.baseline_chunks, args.baseline_embeddings)
        collections["reference"] = (args.output / "reference.json", args.output / "reference.npz")

    report = {"question": question, "input": "voice" if args.wav else "text", "collections": {}}
    loaded = {}
    for name, (chunk_path, vector_path) in collections.items():
        chunks = [TextChunk.from_dict(row) for row in json.loads(chunk_path.read_text(encoding="utf-8"))]
        with np.load(vector_path) as data:
            vectors = data["embeddings"]
        if len(chunks) != len(vectors):
            raise ValueError(f"Chunk and embedding counts differ in {name}")
        loaded[name] = chunks, vectors
        retriever = ChunkRetriever(chunks, vectors, engine)
        report["collections"][name] = rag.answer_with_rag(question, retriever.retrieve(question, args.top_k))
    if "previous" in loaded:
        previous_chunks, previous_vectors = loaded["previous"]
        audio_chunks, audio_vectors = loaded["whisper"]
        combined = np.concatenate((previous_vectors, audio_vectors))
        retriever = ChunkRetriever(previous_chunks + audio_chunks, combined, engine)
        report["collections"]["previous_plus_whisper"] = rag.answer_with_rag(
            question, retriever.retrieve(question, args.top_k)
        )
    write_json(args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whisper", default="kinit/whisper-base-sk")
    parser.add_argument("--output", type=Path, default=Path("audio_collection"))
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("build")
    index.add_argument("parquet", type=Path)
    index.add_argument("--limit", type=positive_int, default=30)
    index.set_defaults(run=build)

    query = commands.add_parser("ask")
    source = query.add_mutually_exclusive_group(required=True)
    source.add_argument("--wav", type=Path)
    source.add_argument("--text")
    query.add_argument("--top-k", type=positive_int, default=3)
    query.add_argument("--backend", choices=("ollama", "transformers"), default="ollama")
    query.add_argument("--model")
    query.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    query.add_argument("--report", type=Path, default=Path("answer.json"))
    query.add_argument("--baseline-chunks", type=Path)
    query.add_argument("--baseline-embeddings", type=Path)
    query.set_defaults(run=answer)

    args = parser.parse_args()
    if args.command == "ask" and bool(args.baseline_chunks) != bool(args.baseline_embeddings):
        parser.error("Provide both baseline files to compare collections.")
    args.run(args)


if __name__ == "__main__":
    main()
