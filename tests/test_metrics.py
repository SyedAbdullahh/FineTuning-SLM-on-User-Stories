import unittest

from src.metrics import aggregate, is_format_compliant, rouge_l_f1, score_pair, simple_overlap, tokenize

STORY = "As a registered user, I want to reset my password so that I can regain access."


class FormatComplianceTest(unittest.TestCase):
    def test_valid_story(self):
        self.assertTrue(is_format_compliant(STORY))

    def test_valid_story_with_an_and_extra_sentence(self):
        self.assertTrue(is_format_compliant("As an admin, I want to ban users so that spam stops. It keeps things clean."))

    def test_missing_benefit(self):
        self.assertFalse(is_format_compliant("As a user, I want to reset my password."))

    def test_multiline_is_normalized(self):
        self.assertTrue(is_format_compliant(STORY.replace(", ", ",\n")))


class OverlapTest(unittest.TestCase):
    def test_ignores_punctuation_and_case(self):
        self.assertEqual(tokenize("Hello, WORLD."), ["hello", "world"])
        self.assertEqual(simple_overlap("reset password.", "Reset Password"), 1.0)

    def test_empty_reference(self):
        self.assertEqual(simple_overlap("", "anything"), 0.0)


class RougeLTest(unittest.TestCase):
    def test_identical(self):
        self.assertAlmostEqual(rouge_l_f1(STORY, STORY), 1.0)

    def test_disjoint(self):
        self.assertEqual(rouge_l_f1("alpha beta", "gamma delta"), 0.0)

    def test_partial(self):
        # LCS("a b c d", "a c e") = "a c" -> P=2/3, R=2/4, F1=4/7
        self.assertAlmostEqual(rouge_l_f1("a b c d", "a c e"), 4 / 7)

    def test_empty_inputs(self):
        self.assertEqual(rouge_l_f1("", ""), 0.0)


class AggregateTest(unittest.TestCase):
    def test_empty(self):
        report = aggregate([])
        self.assertEqual(report["samples_evaluated"], 0)
        self.assertEqual(report["format_compliance_rate"], 0.0)

    def test_averages(self):
        rows = [score_pair(STORY, STORY), score_pair(STORY, "nothing useful")]
        report = aggregate(rows)
        self.assertEqual(report["samples_evaluated"], 2)
        self.assertEqual(report["format_compliance_rate"], 0.5)
        self.assertAlmostEqual(report["average_rouge_l"], 0.5)

    def test_limits_examples(self):
        rows = [score_pair(STORY, STORY)] * 15
        self.assertEqual(len(aggregate(rows, max_examples=3)["examples"]), 3)


if __name__ == "__main__":
    unittest.main()
