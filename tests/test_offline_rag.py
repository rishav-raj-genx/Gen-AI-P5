import unittest

from evaluator import evaluate_question
from offline_rag import extractive_answer


class OfflineRagTests(unittest.TestCase):
    def setUp(self):
        self.sick_leave_doc = {
            "page_content": (
                "#### Policy 03.02: Paid sick leave\n"
                "Full-time employees receive eight paid sick days per calendar year."
            ),
            "metadata": {"page": 4, "chunk_id": 10},
        }

    def test_extracts_a_cited_verbatim_passage(self):
        answer = extractive_answer(
            "How many days of paid sick leave do full-time employees get?",
            [self.sick_leave_doc],
        )

        self.assertIn("Page 5", answer)
        self.assertIn("Chunk #10", answer)
        self.assertIn("> Full-time employees receive eight paid sick days per calendar year.", answer)

    def test_abstains_when_retrieved_text_does_not_match_query(self):
        answer = extractive_answer(
            "Can I bring a pet dog to work?",
            [{"page_content": "Workplace schedules are set by the site manager.", "metadata": {}}],
        )

        self.assertIn("couldn't find a sufficiently relevant answer", answer)

    def test_includes_a_secondary_passage_for_multi_part_questions(self):
        answer = extractive_answer(
            "What are standard office hours and break schedules?",
            [{
                "page_content": (
                    "Standard office hours are Monday through Friday, 9:00 a.m. to 5:30 p.m. "
                    "local time. Employees receive a 30-minute unpaid meal break."
                ),
                "metadata": {"page": 3},
            }],
        )

        self.assertIn("Standard office hours", answer)
        self.assertIn("9:00 a.m. to 5:30 p.m.", answer)
        self.assertIn("30-minute unpaid meal break", answer)

    def test_known_benchmark_metrics_are_computed_offline(self):
        answer = extractive_answer(
            "How many days of paid sick leave do full-time employees get?",
            [self.sick_leave_doc],
        )
        result = evaluate_question(
            question="How many days of paid sick leave do full-time employees get?",
            retrieved_docs=[self.sick_leave_doc],
            answer=answer,
            relevant_doc_ids=[10],
            reference_answer=(
                "Under Policy 03.02 (Page 5), full-time employees receive eight paid sick days "
                "per calendar year."
            ),
            k=3,
            cost=99.0,
        )

        self.assertEqual(result["hit_rate_at_k"], 1)
        self.assertEqual(result["groundedness"], 1)
        self.assertEqual(result["correctness"], 1)
        self.assertEqual(result["refusal"], 0)
        self.assertEqual(result["cost"], 0.0)

    def test_unlabelled_question_reports_unavailable_reference_metrics(self):
        answer = extractive_answer("What is the leave policy?", [self.sick_leave_doc])
        result = evaluate_question(
            question="What is the leave policy?",
            retrieved_docs=[self.sick_leave_doc],
            answer=answer,
        )

        self.assertIsNone(result["hit_rate_at_k"])
        self.assertIsNone(result["correctness"])

    def test_out_of_scope_benchmark_refusal_is_scored(self):
        question = "Can I bring a pet dog to work?"
        answer = extractive_answer(question, [self.sick_leave_doc])
        result = evaluate_question(
            question=question,
            retrieved_docs=[self.sick_leave_doc],
            answer=answer,
            relevant_doc_ids=[],
            reference_answer=(
                "The Alderbridge Employee Rulebook does not contain a policy covering "
                "bringing pets or dogs to work."
            ),
        )

        self.assertEqual(result["hit_rate_at_k"], 0)
        self.assertEqual(result["groundedness"], 1)
        self.assertEqual(result["correctness"], 1)
        self.assertEqual(result["refusal"], 1)

    def test_non_extractive_answer_fails_groundedness(self):
        result = evaluate_question(
            question="How many sick days?",
            retrieved_docs=[self.sick_leave_doc],
            answer="Employees receive unlimited paid leave.",
        )

        self.assertEqual(result["groundedness"], 0)


if __name__ == "__main__":
    unittest.main()
