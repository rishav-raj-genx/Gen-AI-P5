from __future__ import annotations

import os
import re
import time
from statistics import mean
from typing import Any, Callable, Sequence


def _extract_doc_id(doc: Any) -> Any:
    if isinstance(doc, dict):
        if doc.get("id") is not None:
            return doc["id"]
        if doc.get("chunk_id") is not None:
            return doc["chunk_id"]
        return (doc.get("metadata") or {}).get("chunk_id")
    metadata = getattr(doc, "metadata", None) or {}
    if metadata.get("chunk_id") is not None:
        return metadata["chunk_id"]
    return getattr(doc, "id", None)


def _extract_doc_text(doc: Any) -> str:
    if isinstance(doc, dict):
        return str(doc.get("text") or doc.get("page_content") or "")
    return str(getattr(doc, "page_content", ""))


def hit_rate_at_k(retrieved_ids: Sequence[Any], relevant_ids: Sequence[Any], k: int = 5) -> int:
    return int(any(doc_id in relevant_ids for doc_id in retrieved_ids[:k]))


def reciprocal_rank(retrieved_ids: Sequence[Any], relevant_ids: Sequence[Any]) -> float:
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1 / rank
    return 0.0


def detect_refusal(answer: str) -> bool:
    refusal_phrases = (
        "i cannot answer",
        "i can't answer",
        "i don't know",
        "not available in the document",
        "not mentioned in the document",
        "i cannot help with that",
        "i'm unable to answer",
        "not covered in the rulebook",
        "not covered in the provided",
        "not mentioned in the rulebook",
        "not mentioned in the provided",
        "does not contain information",
        "does not contain any information",
        "does not mention",
        "does not cover",
        "does not specify",
        "not specified in the rulebook",
        "not stated in the rulebook",
        "not provided in the context",
        "no information about",
        "cannot find information",
        "could not find information",
        "couldn't find a sufficiently relevant answer",
    )
    normalized = (answer or "").lower()
    return any(phrase in normalized for phrase in refusal_phrases)


def _offline_groundedness(
    answer: str, retrieved_docs: Sequence[Any], refusal: bool
) -> tuple[int, str]:
    if refusal:
        return 1, "The system abstained rather than asserting unsupported facts."

    quoted_passages = re.findall(r"^>\s*(.+)$", answer or "", re.MULTILINE)
    if not quoted_passages:
        return 0, "No verbatim cited passage was found in the answer."

    document_texts = [
        " ".join(_extract_doc_text(doc).lower().split()) for doc in retrieved_docs
    ]
    for passage in quoted_passages:
        normalized = " ".join(passage.lower().split())
        if not any(normalized in text for text in document_texts):
            return 0, "At least one displayed passage is not verbatim from retrieved context."
    return 1, "Displayed passages were verified against retrieved context."


def _offline_correctness(
    answer: str, reference_answer: str | None, refusal: bool
) -> int | None:
    if reference_answer is None:
        return None

    reference = reference_answer.lower()
    if refusal:
        return int(
            any(phrase in reference for phrase in ("does not contain", "does not cover", "not covered"))
        )

    stop_words = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
                  "in", "is", "it", "of", "on", "or", "the", "to", "with"}

    def content_terms(text: str) -> set[str]:
        terms = set(re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower()))
        return terms - stop_words

    expected_terms = content_terms(reference_answer)
    if not expected_terms:
        return 0
    answer_terms = content_terms(answer)
    coverage = len(expected_terms & answer_terms) / len(expected_terms)
    required_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", reference_answer))
    answer_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", answer))
    return int(coverage >= 0.4 and required_numbers.issubset(answer_numbers))


def evaluate_question(
    question: str,
    retrieved_docs: Sequence[Any],
    answer: str,
    relevant_doc_ids: Sequence[Any] | None = None,
    reference_answer: str | None = None,
    k: int = 5,
    cost: float = 0.0,
    delay: float = 0.0,
    was_refused: bool | None = None,
) -> dict[str, Any]:
    """Evaluate an offline extractive RAG turn without network calls."""
    retrieved_ids = [_extract_doc_id(doc) for doc in retrieved_docs]
    refusal = detect_refusal(answer) if was_refused is None else bool(was_refused)
    if relevant_doc_ids is None:
        hit = None
        mrr = None
    else:
        hit = hit_rate_at_k(retrieved_ids, relevant_doc_ids, k)
        mrr = reciprocal_rank(retrieved_ids, relevant_doc_ids)

    groundedness, groundedness_note = _offline_groundedness(answer, retrieved_docs, refusal)
    correctness = _offline_correctness(answer, reference_answer, refusal)
    correctness_note = (
        "No reference answer is available for this question."
        if reference_answer is None
        else "Correctness uses reference-term coverage and required numeric facts."
    )
    return {
        "question": question,
        "hit_rate_at_k": hit,
        "mrr": mrr,
        "groundedness": groundedness,
        "correctness": correctness,
        "refusal": int(refusal),
        "cost": 0.0,
        "delay_seconds": delay,
        "evaluation_note": f"{groundedness_note} {correctness_note}",
    }


def calculate_summary(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def average_metric(key: str) -> float | None:
        values = [result[key] for result in results if result.get(key) is not None]
        return mean(values) if values else None

    return {
        "Hit Rate at K": average_metric("hit_rate_at_k"),
        "MRR": average_metric("mrr"),
        "Groundedness": average_metric("groundedness"),
        "Correctness": average_metric("correctness"),
        "Refusal Rate": average_metric("refusal"),
        "Average Cost": average_metric("cost"),
        "Average Delay (seconds)": average_metric("delay_seconds"),
        "Total Questions": len(results),
    }


def display_results(results: Sequence[dict[str, Any]]) -> None:
    print("\n========== OFFLINE RAG EVALUATION ==========\n")
    for index, result in enumerate(results, start=1):
        print(f"\nQuestion {index}: {result['question']}")
        for key, value in result.items():
            if key != "question":
                print(f"{key}: {value}")

    print("\n========== FINAL SUMMARY ==========\n")
    for metric, score in calculate_summary(results).items():
        print(f"{metric}: {score}")


ALDERBRIDGE_BENCHMARK: list[dict[str, Any]] = [
    {
        "question": "What are standard office hours and break schedules?",
        "relevant_doc_ids": [7, 8],
        "reference_answer": (
            "Under Policy 02.01 (Page 4), standard office hours are Monday through Friday, "
            "9:00 a.m. to 5:30 p.m. local time, with a 30-minute unpaid meal break."
        ),
    },
    {
        "question": "How many days of paid sick leave do full-time employees get?",
        "relevant_doc_ids": [10, 12],
        "reference_answer": (
            "Under Policy 03.02 (Page 5), full-time employees receive eight paid sick days per "
            "calendar year, with proportional allocations for part-time and midyear hires."
        ),
    },
    {
        "question": "What are the rules on gifts and conflicts of interest?",
        "relevant_doc_ids": [14, 15],
        "reference_answer": (
            "Under Policy 04.03 (Page 6), employees must disclose personal or financial interests "
            "that could affect hiring, purchasing, or customer decisions, cash or cash equivalents "
            "from suppliers or customers are prohibited, and written approval is required before "
            "accepting any business gift worth more than US$50."
        ),
    },
    {
        "question": "Can I work remotely, and how many days per week are allowed?",
        "relevant_doc_ids": [12],
        "reference_answer": (
            "Under Policy 03.04 (Page 5), employees whose duties can be done remotely may request "
            "up to two remote days per workweek with written manager approval."
        ),
    },
    {
        "question": "What is the notice period for resignation and what must be returned?",
        "relevant_doc_ids": [21],
        "reference_answer": (
            "Under Policy 06.03 (Page 8), resignations must be submitted in writing to your manager "
            "and People Operations with at least 14 calendar days' notice where practicable, and "
            "employees must complete handover and return company devices, badges, keys, and records "
            "by the last working day."
        ),
    },
    {
        "question": "Can I bring a pet dog to work?",
        "relevant_doc_ids": [],
        "reference_answer": (
            "The Alderbridge Employee Rulebook does not contain a policy covering bringing pets "
            "or dogs to work."
        ),
    },
]

_QUICK_QUERY_ALIASES: dict[str, int] = {
    "what are standard office hours and breaks?": 0,
    "how many days of paid sick leave do i get?": 1,
    "can i work remotely, and what is the policy?": 3,
    "what is the notice period for resignation?": 4,
}


def lookup_benchmark_case(question: str) -> dict[str, Any] | None:
    normalized = " ".join((question or "").strip().lower().split())
    for case in ALDERBRIDGE_BENCHMARK:
        if " ".join(case["question"].lower().split()) == normalized:
            return case
    alias_index = _QUICK_QUERY_ALIASES.get(normalized)
    return ALDERBRIDGE_BENCHMARK[alias_index] if alias_index is not None else None


def run_benchmark_evaluation(
    ask_fn: Callable[[str], tuple[Sequence[Any], str, float]],
    cases: Sequence[dict[str, Any]] | None = None,
    *,
    k: int = 3,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dataset = list(cases) if cases is not None else ALDERBRIDGE_BENCHMARK
    results = []
    for index, case in enumerate(dataset, start=1):
        question = case["question"]
        if progress_callback:
            progress_callback(index, len(dataset), question)
        start = time.perf_counter()
        retrieved_docs, answer, cost = ask_fn(question)
        delay = round(time.perf_counter() - start, 3)
        results.append(
            evaluate_question(
                question=question,
                retrieved_docs=retrieved_docs,
                answer=answer,
                relevant_doc_ids=case.get("relevant_doc_ids"),
                reference_answer=case.get("reference_answer"),
                k=k,
                cost=cost,
                delay=delay,
            )
        )
    return results, calculate_summary(results)


def main() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not os.path.exists("./chroma_db"):
        import rag_pdf
        rag_pdf.main()

    import chat

    results, summary = run_benchmark_evaluation(chat.run_rag_turn, k=3)
    display_results(results)
    return results, summary


if __name__ == "__main__":
    main()
