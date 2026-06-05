from __future__ import annotations

from techradar.schema.document import Chunk, DocType, Document


CHUNK_CONFIG: dict[DocType, tuple[int, int]] = {
    DocType.arxiv_paper:         (512, 64),
    DocType.technical_report:    (512, 64),
    DocType.regulatory_order:    (256, 32),
    DocType.reliability_standard:(256, 32),
    DocType.github_repo:         (256, 0),
    DocType.whitepaper:          (384, 48),
}

DEFAULT_CONFIG = (384, 48)


def _token_chunks(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += size - overlap

    return chunks


def chunk_document(doc: Document) -> list[Chunk]:
    text = doc.full_text or doc.abstract or doc.title
    if not text:
        return []

    size, overlap = CHUNK_CONFIG.get(doc.doc_type, DEFAULT_CONFIG)
    raw_chunks = _token_chunks(text, size, overlap)

    return [
        Chunk(
            chunk_id=Chunk.make_id(doc.document_id, i),
            document_id=doc.document_id,
            kb_bucket=doc.kb_bucket,
            source=doc.source,
            doc_type=doc.doc_type,
            chunk_index=i,
            chunk_text=text,
            pub_date=doc.pub_date,
            is_stale=doc.is_stale,
        )
        for i, text in enumerate(raw_chunks)
    ]
