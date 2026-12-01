import unittest

from src.config import SYSTEM_PROMPT
from src.prompts import ASSISTANT_TAG, build_prompt, extract_completion


class BuildPromptTest(unittest.TestCase):
    def test_contains_system_prompt_and_requirement(self):
        prompt = build_prompt("Users can reset passwords.")
        self.assertIn(SYSTEM_PROMPT, prompt)
        self.assertIn("Requirement: Users can reset passwords.", prompt)
        self.assertTrue(prompt.endswith(f"{ASSISTANT_TAG}\n"))

    def test_normalizes_whitespace(self):
        self.assertEqual(build_prompt("  a \n b  "), build_prompt("a b"))

    def test_rejects_empty_requirement(self):
        with self.assertRaises(ValueError):
            build_prompt("   ")


class ExtractCompletionTest(unittest.TestCase):
    def test_strips_echoed_prompt(self):
        text = build_prompt("x") + "As a user, I want to log in so that I can work."
        self.assertEqual(extract_completion(text), "As a user, I want to log in so that I can work.")

    def test_strips_eos_and_trailing_text(self):
        self.assertEqual(extract_completion("story.<|im_end|>junk", "<|im_end|>"), "story.")

    def test_plain_text_passthrough(self):
        self.assertEqual(extract_completion("  hello  "), "hello")


if __name__ == "__main__":
    unittest.main()
