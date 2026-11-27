import os
import re
from math import sqrt
from typing import Any, Sequence

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

_STOP_WORDS = {
    "a", "about", "after", "all", "am", "an", "and", "are", "as", "at", "be",
    "can", "could", "do", "does", "for", "from", "get", "how", "i", "in", "is",
    "it", "me", "of", "on", "or", "please", "regarding", "should", "the", "their",
    "they", "this", "to", "under", "was", "what", "when", "where", "which", "who",
    "why", "with", "would", "you",
}


def _tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower())
    normalized = set()
    for token in tokens:
        if token in _STOP_WORDS:
            continue
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
            token = token[:-1]
        normalized.add(token)
    return normalized


def load_local_embeddings():
    """Load the cached sentence-transformer model without contacting Hugging Face."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu", "local_files_only": True},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_mmr_retriever(vectorstore: Any):
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.7},
    )


def extractive_answer(question: str, retrieved_docs: Sequence[Any], max_sentences: int = 3) -> str:
    """Return short, verbatim passages that overlap the query, or conservatively abstain."""
    query_terms = _tokens(question)
    if not query_terms:
        return _refusal()

    candidates = []
    seen = set()
    for doc_index, doc in enumerate(retrieved_docs):
        if isinstance(doc, dict):
            text = str(doc.get("text") or doc.get("page_content") or "")
            metadata = doc.get("metadata") or {}
        else:
            text = str(getattr(doc, "page_content", ""))
            metadata = getattr(doc, "metadata", None) or {}

        for sentence_index, sentence in enumerate(
            re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+", text.strip())
        ):
            sentence = sentence.strip()
            sentence_terms = _tokens(sentence)
            overlap = query_terms & sentence_terms
            normalized = " ".join(sentence.lower().split())
            if not overlap or not normalized or normalized in seen:
                continue
            seen.add(normalized)
            page = metadata.get("page")
            page_label = int(page) + 1 if isinstance(page, int) else page
            if overlap:
                candidates.append(
                    (
                        len(overlap) / sqrt(max(len(sentence_terms), 1)),
                        len(overlap),
                        doc_index,
                        sentence_index,
                        page_label,
                        metadata.get("chunk_id"),
                        sentence,
                        overlap,
                    )
                )

    minimum_overlap = 1 if len(query_terms) <= 2 else 2
    if not any(candidate[1] >= minimum_overlap for candidate in candidates):
        return _refusal()

    candidates.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    primary = [candidate for candidate in candidates if candidate[1] >= minimum_overlap]
    secondary = [candidate for candidate in candidates if candidate[1] < minimum_overlap]
    candidates = primary + secondary
    excerpts = []
    covered_terms = set()
    for _, _, _, _, page, chunk_id, sentence, overlap in candidates:
        if excerpts and not overlap - covered_terms:
            continue
        citation = f"Page {page}" if page is not None else "Retrieved source"
        if chunk_id is not None:
            citation += f" · Chunk #{chunk_id}"
        excerpts.append(f"**{citation}**\n\n> {sentence}")
        covered_terms.update(overlap)
        if len(excerpts) >= max_sentences:
            break
    return "\n\n".join(excerpts)


def _refusal() -> str:
    return (
        "I couldn't find a sufficiently relevant answer in the retrieved Rulebook passages. "
        "Please rephrase your question or consult People Operations."
    )
