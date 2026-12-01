import unittest

from src.tokenization import IGNORE_INDEX, encode_example, pad_labels, tokenize_batch


class FakeTokenizer:
    """Whitespace tokenizer: each word maps to its length, EOS maps to 0."""

    eos_token = " <eos>"

    def encode(self, text, add_special_tokens=False):
        return [0 if word == "<eos>" else len(word) for word in text.split()]


class EncodeExampleTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()

    def test_masks_prompt_tokens(self):
        encoded = encode_example("aa bbb", "c dd", self.tokenizer, max_length=16)
        self.assertEqual(encoded["input_ids"], [2, 3, 1, 2, 0])
        self.assertEqual(encoded["labels"], [IGNORE_INDEX, IGNORE_INDEX, 1, 2, 0])
        self.assertEqual(encoded["attention_mask"], [1] * 5)

    def test_truncates_prompt_from_left_to_keep_completion(self):
        encoded = encode_example("a bb ccc dddd", "ee f", self.tokenizer, max_length=5)
        self.assertEqual(encoded["input_ids"], [3, 4, 2, 1, 0])
        self.assertEqual(encoded["labels"], [IGNORE_INDEX, IGNORE_INDEX, 2, 1, 0])

    def test_completion_longer_than_max_length(self):
        encoded = encode_example("a", "b cc ddd", self.tokenizer, max_length=2)
        self.assertEqual(encoded["input_ids"], [1, 2])
        self.assertEqual(encoded["labels"], [1, 2])

    def test_rejects_non_positive_max_length(self):
        with self.assertRaises(ValueError):
            encode_example("a", "b", self.tokenizer, max_length=0)

    def test_batch(self):
        batch = {"prompt": ["a", "bb"], "output": ["c", "dd"]}
        result = tokenize_batch(batch, self.tokenizer, max_length=8)
        self.assertEqual(len(result["input_ids"]), 2)
        self.assertEqual(result["labels"][1], [IGNORE_INDEX, 2, 0])


class PadLabelsTest(unittest.TestCase):
    def test_pads_and_truncates(self):
        self.assertEqual(pad_labels([[1], [1, 2, 3]], 2), [[1, IGNORE_INDEX], [1, 2]])


if __name__ == "__main__":
    unittest.main()
