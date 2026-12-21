import json
import tempfile
import unittest
from pathlib import Path

from pypdf import PdfWriter

from pipeline import ROOT, SAMPLE_PDF, Passage, Retriever, read_passages


class FixtureEncoder:
    def encode(self, texts):
        return [[2.0, 0.0] if "leave" in text.lower() else [0.0, 3.0] for text in texts]


class PipelineTest(unittest.TestCase):
    def test_fixture_has_ten_labeled_cases_across_five_extractable_pages(self):
        pages = read_passages(SAMPLE_PDF)
        cases = json.loads((ROOT / "data" / "source-page-eval.json").read_text(encoding="utf-8"))
        self.assertEqual([p.page for p in pages], [1, 2, 3, 4, 5])
        self.assertEqual(len(cases), 10)
        self.assertEqual(len({case["question"] for case in cases}), 10)
        self.assertEqual({case["page"] for case in cases}, {1, 2, 3, 4, 5})
        for case in cases:
            self.assertTrue(case["expected_answer"])
        self.assertIn("seven calendar days", pages[0].text)

    def test_empty_pdf_gives_clear_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blank.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=100, height=100)
            writer.write(path)
            with self.assertRaisesRegex(ValueError, "no extractable text"):
                read_passages(path)

    def test_ranked_hits_keep_passage_text_and_page(self):
        leave = Passage(1, "Leave must be requested.")
        travel = Passage(2, "Receipts are due after travel.")
        retriever = Retriever([travel, leave], FixtureEncoder())
        self.assertEqual(retriever.search("annual leave?", k=9), [leave, travel])
        self.assertEqual(retriever.search("travel?", k=1), [travel])
        with self.assertRaises(ValueError):
            retriever.search(" ")
        with self.assertRaises(ValueError):
            retriever.search("leave?", k=0)
