import argparse
import os
import sys
import time

from offline_rag import build_mmr_retriever, extractive_answer, load_local_embeddings

import chromadb
from langchain_chroma import Chroma

from evaluator import (
    calculate_summary,
    display_results,
    evaluate_question,
    lookup_benchmark_case,
    run_benchmark_evaluation,
)

# 1. Connect to the local vector database
DB_DIR = "./chroma_db"
COLLECTION_NAME = "alderbridge_employee_rulebook"

if not os.path.exists(DB_DIR):
    print(f"Error: Database directory '{DB_DIR}' not found. Please run rag_pdf.py first to build the index.")
    sys.exit(1)

print("Connecting to local Chroma database...")
client = chromadb.PersistentClient(path=DB_DIR)
vectorstore = Chroma(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding_function=load_local_embeddings(),
)

# 2. Build MMR Retriever
retriever = build_mmr_retriever(vectorstore)


def run_rag_turn(question: str):
    """Retrieve local passages and return `(docs, answer, cost)`."""
    docs = retriever.invoke(question)
    return docs, extractive_answer(question, docs), 0.0


def ask_chatbot(question: str, evaluate: bool = True, eval_history: list | None = None):
    """Answer with local excerpts and optionally print offline metrics."""
    start = time.perf_counter()
    docs, answer, cost = run_rag_turn(question)
    delay = round(time.perf_counter() - start, 3)

    print("\n" + "=" * 70)
    print(f"QUESTION: {question}")
    print("=" * 70)
    print(f"\n[Extractive Answer]:\n{answer}\n")

    if evaluate:
        matched_case = lookup_benchmark_case(question)
        eval_result = evaluate_question(
            question=question,
            retrieved_docs=docs,
            answer=answer,
            relevant_doc_ids=matched_case.get("relevant_doc_ids") if matched_case else None,
            reference_answer=matched_case.get("reference_answer") if matched_case else None,
            k=3,
            cost=cost,
            delay=delay,
        )
        if eval_history is not None:
            eval_history.append(eval_result)

        print("-" * 70)
        print("OFFLINE EVALUATION METRICS:")
        print(f"  • Hit Rate @ 3 : {eval_result['hit_rate_at_k']}")
        print(f"  • MRR          : {eval_result['mrr']}")
        print(f"  • Groundedness : {eval_result['groundedness']}")
        print(f"  • Correctness  : {eval_result['correctness']}")
        print(f"  • Refusal      : {eval_result['refusal']}")
        print(f"  • Delay (s)    : {eval_result['delay_seconds']}")
        print(f"  • Local Cost   : ${eval_result['cost']:.6f}")
        print(f"  • Notes        : {eval_result['evaluation_note']}")

    print("-" * 70)
    print("CITATIONS & SOURCES:")
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page", 0) + 1
        chunk_id = doc.metadata.get("chunk_id", "N/A")
        first_line = doc.page_content.strip().split("\n")[0]
        print(f"  • Source {i}: Page {page} (Chunk #{chunk_id}) -> {first_line[:80]}")
    print("=" * 70 + "\n")


def run_cli_benchmark():
    """Run the full benchmark evaluation suite in the terminal."""
    print("Running the offline RAG benchmark...")
    results, _ = run_benchmark_evaluation(
        run_rag_turn,
        k=3,
    )
    display_results(results)


def interactive_chat(evaluate: bool = True):
    print("\n" + "=" * 70)
    print("  Alderbridge Employee Rulebook Chatbot  ")
    print("=" * 70)
    print("Ask any question about company policies, working hours, leave, expenses, etc.")
    print("Commands: 'eval' (run benchmark), 'summary' (session metrics), 'exit'/'quit'/'q'\n")

    eval_history = []

    while True:
        try:
            user_input = input("You > ").strip()
            if not user_input:
                continue
            cmd = user_input.lower()
            if cmd in ["exit", "quit", "q"]:
                if eval_history:
                    print("\nSession Evaluation Summary:")
                    for metric, value in calculate_summary(eval_history).items():
                        print(f"  {metric}: {value}")
                print("Goodbye!")
                break
            if cmd == "eval":
                run_cli_benchmark()
                continue
            if cmd == "summary":
                if not eval_history:
                    print("No evaluated questions in this session yet.\n")
                else:
                    print("\nSession Evaluation Summary:")
                    for metric, value in calculate_summary(eval_history).items():
                        print(f"  {metric}: {value}")
                    print()
                continue
            ask_chatbot(user_input, evaluate=evaluate, eval_history=eval_history)
        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser(description="Alderbridge Employee Rulebook CLI Chatbot")
    arg_parser.add_argument("question", nargs="*", help="Optional single question to ask")
    arg_parser.add_argument("--eval", action="store_true", help="Run the full RAG benchmark evaluation suite")
    arg_parser.add_argument("--no-eval", action="store_true", help="Disable per-question offline metrics")
    args = arg_parser.parse_args()

    if args.eval:
        run_cli_benchmark()
    elif args.question:
        ask_chatbot(" ".join(args.question), evaluate=not args.no_eval)
    else:
        interactive_chat(evaluate=not args.no_eval)
