import json
import unittest
from unittest.mock import MagicMock, patch

from src.lib.rag.embeddings import GeminiEmbeddings


def _response(vectors):
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(
        {"embeddings": [{"values": vector} for vector in vectors]}
    ).encode("utf-8")
    return response


class GeminiEmbeddingsTests(unittest.TestCase):
    @patch("src.lib.rag.embeddings.urlopen")
    def test_document_embeddings_batch_and_normalize(self, urlopen_mock):
        urlopen_mock.side_effect = [
            _response([[3, 4], [0, 2]]),
            _response([[-3, 4]]),
        ]
        client = GeminiEmbeddings(
            api_key="test-key",
            output_dimensionality=2,
            batch_size=2,
        )

        vectors = client.embed_documents(["first", "second", "third"])

        self.assertEqual(len(vectors), 3)
        self.assertEqual(vectors[0], [0.6, 0.8])
        self.assertEqual(vectors[1], [0.0, 1.0])
        self.assertEqual(urlopen_mock.call_count, 2)
        first_request = json.loads(urlopen_mock.call_args_list[0].args[0].data)
        self.assertEqual(len(first_request["requests"]), 2)
        self.assertEqual(first_request["requests"][0]["taskType"], "RETRIEVAL_DOCUMENT")

    @patch("src.lib.rag.embeddings.urlopen")
    def test_query_uses_retrieval_query_task(self, urlopen_mock):
        urlopen_mock.return_value = _response([[3, 4]])
        client = GeminiEmbeddings(api_key="test-key", output_dimensionality=2)

        vector = client.embed_query("a question")

        self.assertEqual(vector, [0.6, 0.8])
        request = json.loads(urlopen_mock.call_args.args[0].data)
        self.assertEqual(request["requests"][0]["taskType"], "RETRIEVAL_QUERY")

    def test_rejects_empty_text_and_missing_api_key(self):
        client = GeminiEmbeddings(api_key="test-key", output_dimensionality=2)
        with self.assertRaises(ValueError):
            client.embed_query("  ")

        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ValueError):
                GeminiEmbeddings(output_dimensionality=2)


if __name__ == "__main__":
    unittest.main()
