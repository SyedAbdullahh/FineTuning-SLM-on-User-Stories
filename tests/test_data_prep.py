import json
import tempfile
import unittest
from pathlib import Path

from src.data_prep import enrich_samples, load_dataset, split_samples, validate_samples


def make_samples(count):
    return [
        {"id": index, "domain": "auth", "input": f"Requirement {index}", "output": f"As a user, I want {index} so that x."}
        for index in range(count)
    ]


class SplitSamplesTest(unittest.TestCase):
    def test_sizes_and_no_overlap(self):
        train, validation, test = split_samples(make_samples(100), 0.8, 0.1, seed=42)
        self.assertEqual((len(train), len(validation), len(test)), (80, 10, 10))
        ids = [s["id"] for s in train + validation + test]
        self.assertEqual(len(ids), len(set(ids)))

    def test_deterministic(self):
        self.assertEqual(split_samples(make_samples(20), 0.5, 0.25, 7), split_samples(make_samples(20), 0.5, 0.25, 7))

    def test_does_not_mutate_input(self):
        samples = make_samples(10)
        split_samples(samples, 0.5, 0.2, 1)
        self.assertEqual([s["id"] for s in samples], list(range(10)))

    def test_invalid_ratios(self):
        for train_ratio, validation_ratio in ((0.9, 0.1), (0.0, 0.1), (0.5, -0.1)):
            with self.subTest(train=train_ratio, validation=validation_ratio):
                with self.assertRaises(ValueError):
                    split_samples(make_samples(10), train_ratio, validation_ratio, 1)


class ValidateSamplesTest(unittest.TestCase):
    def test_accepts_valid(self):
        validate_samples(make_samples(3))

    def test_rejects_empty_dataset(self):
        with self.assertRaises(ValueError):
            validate_samples([])

    def test_rejects_missing_field(self):
        samples = make_samples(2)
        del samples[1]["output"]
        with self.assertRaisesRegex(ValueError, "missing fields: output"):
            validate_samples(samples)

    def test_rejects_blank_input(self):
        samples = make_samples(2)
        samples[0]["input"] = "  "
        with self.assertRaises(ValueError):
            validate_samples(samples)

    def test_rejects_duplicate_ids(self):
        samples = make_samples(2)
        samples[1]["id"] = 0
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_samples(samples)


class LoadAndEnrichTest(unittest.TestCase):
    def test_load_accepts_wrapped_and_bare_lists(self):
        with tempfile.TemporaryDirectory() as tmp:
            wrapped = Path(tmp) / "wrapped.json"
            bare = Path(tmp) / "bare.json"
            wrapped.write_text(json.dumps({"samples": make_samples(2)}), encoding="utf-8")
            bare.write_text(json.dumps(make_samples(2)), encoding="utf-8")
            self.assertEqual(load_dataset(wrapped), load_dataset(bare))

    def test_enrich_adds_prompt_and_text(self):
        row = enrich_samples(make_samples(1))[0]
        self.assertIn("Requirement: Requirement 0", row["prompt"])
        self.assertEqual(row["text"], row["prompt"] + row["output"])

    def test_real_dataset_is_valid(self):
        dataset = Path(__file__).resolve().parents[1] / "user_story_dataset.json"
        self.assertEqual(len(load_dataset(dataset)), 500)


if __name__ == "__main__":
    unittest.main()
