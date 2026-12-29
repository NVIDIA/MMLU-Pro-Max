import json
import unittest
from pathlib import Path

import pandas as pd

from postprocessors import BinaryPostprocessor, MCQPostprocessor


class MCQPostprocessorTests(unittest.TestCase):
    def test_bracketed_choices_from_multiprompt_templates(self):
        prompts_path = Path(__file__).resolve().parents[1] / "data" / "prompts.json"
        prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
        self.assertTrue(any("[the_answer_letter]" in text for text in prompts["multiprompt"]))
        frame = pd.DataFrame({"generation": [
            "The best answer is [B].", "The answer is (C).", "The final answer is D.",
        ]})
        result = MCQPostprocessor().process(frame)
        self.assertEqual(result["extracted_answer"].tolist(), ["B", "C", "D"])


class BinaryPostprocessorTests(unittest.TestCase):
    def test_missing_generation_does_not_interrupt_the_batch(self):
        frame = pd.DataFrame({"generation": [
            "The answer is (Correct).", "  \n", None, float("nan"), "incorrect",
        ]})
        result = BinaryPostprocessor().process(frame)
        self.assertEqual(result["extracted_answer"].tolist(), [
            "correct", "unparsed", "unparsed", "unparsed", "incorrect",
        ])

    def test_last_nonempty_line_with_alternate_marker(self):
        frame = pd.DataFrame({"reply": [
            "Analysis\nThe answer provided is (incorrect).\n\n",
            "The answer provided is (Correct).",
            "The answer is",
        ]})
        result = BinaryPostprocessor(generation_key="reply", answer_key="label").process(frame)
        self.assertEqual(result["label"].tolist(), ["incorrect", "correct", "unparsed"])
