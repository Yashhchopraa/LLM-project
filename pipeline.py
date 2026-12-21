"""PDF retrieval using an in-memory FAISS index and one-based page citations."""

from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
SAMPLE_PDF = ROOT / "data" / "sample-policy.pdf"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@dataclass(frozen=True)
class Passage:
    page: int
    text: str


def read_passages(pdf_path):
    passages = []
    for page, raw_page in enumerate(PdfReader(pdf_path).pages, start=1):
        words = (raw_page.extract_text() or "").split()
        for offset in range(0, len(words), 64):
            passages.append(Passage(page, " ".join(words[offset : offset + 80])))
            if offset + 80 >= len(words):
                break
    if not passages:
        raise ValueError("The PDF contains no extractable text; scanned PDFs need OCR.")
    return passages


class Retriever:
    def __init__(self, passages, encoder):
        self.passages = passages
        self.encoder = encoder
        vectors = self._encode([passage.text for passage in passages])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _encode(self, texts):
        vectors = np.array(self.encoder.encode(texts), dtype=np.float32, order="C")
        faiss.normalize_L2(vectors)
        return vectors

    def search(self, question, k=3):
        if not question.strip() or k < 1:
            raise ValueError("Provide a non-empty question and a positive result count.")
        _, positions = self.index.search(self._encode([question]), min(k, self.index.ntotal))
        return [self.passages[position] for position in positions[0] if position >= 0]


def create_retriever(pdf_path=SAMPLE_PDF):
    from sentence_transformers import SentenceTransformer

    passages = read_passages(pdf_path)
    encoder = SentenceTransformer(
        EMBEDDING_MODEL,
        revision=EMBEDDING_REVISION,
        device="cpu",
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    return Retriever(passages, encoder)
