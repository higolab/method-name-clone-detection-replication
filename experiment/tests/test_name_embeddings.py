from __future__ import annotations

import unittest

from rename.good_name.embedding_validation import (
    EmbeddingResponse,
    EmbeddingResponseItem,
    NameEmbeddingProtocolError,
    validate_embedding_response,
)


class NameEmbeddingValidationTest(unittest.TestCase):
    def test_maps_names_by_validated_response_index(self) -> None:
        embeddings, dimension = validate_embedding_response(
            EmbeddingResponse(
                "embedding-model",
                (
                    EmbeddingResponseItem(1, [3.0, 4.0]),
                    EmbeddingResponseItem(0, [4.0, 3.0]),
                ),
                {"prompt_tokens": 2, "total_tokens": 2},
            ),
            ["readValue", "writeValue"],
            "embedding-model",
            None,
        )

        self.assertEqual(dimension, 2)
        self.assertEqual(embeddings["readValue"].vector, [4.0, 3.0])
        self.assertEqual(embeddings["writeValue"].vector, [3.0, 4.0])

    def test_rejects_invalid_embedding_response_semantics(self) -> None:
        cases = {
            "cardinality": EmbeddingResponse(
                "embedding-model", (EmbeddingResponseItem(0, [1.0]),), None
            ),
            "index": EmbeddingResponse(
                "embedding-model",
                (
                    EmbeddingResponseItem(1, [1.0]),
                    EmbeddingResponseItem(1, [2.0]),
                ),
                None,
            ),
            "non-finite": EmbeddingResponse(
                "embedding-model",
                (
                    EmbeddingResponseItem(0, [float("inf")]),
                    EmbeddingResponseItem(1, [2.0]),
                ),
                None,
            ),
            "zero norm": EmbeddingResponse(
                "embedding-model",
                (
                    EmbeddingResponseItem(0, [0.0]),
                    EmbeddingResponseItem(1, [2.0]),
                ),
                None,
            ),
            "requested model": EmbeddingResponse(
                "wrong-model",
                (
                    EmbeddingResponseItem(0, [1.0]),
                    EmbeddingResponseItem(1, [2.0]),
                ),
                None,
            ),
        }
        for message, response in cases.items():
            with self.subTest(message=message):
                with self.assertRaisesRegex(NameEmbeddingProtocolError, message):
                    validate_embedding_response(
                        response,
                        ["readValue", "writeValue"],
                        "embedding-model",
                        None,
                    )


if __name__ == "__main__":
    unittest.main()
