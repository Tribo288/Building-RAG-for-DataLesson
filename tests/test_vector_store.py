import json
import unittest
from unittest.mock import MagicMock, patch

from src.lib.rag.vector_store import SupabaseVectorStore


def _response(payload):
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(payload).encode("utf-8")
    return response


class SupabaseVectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = SupabaseVectorStore(
            url="https://example.supabase.co",
            api_key="test-key",
            embedding_dimension=2,
        )

    @patch("src.lib.rag.vector_store.urlopen")
    def test_insert_posts_chunks_with_vectors_and_metadata(self, urlopen_mock):
        urlopen_mock.return_value = _response([{"id": 1}, {"id": 2}])

        result = self.store.insert_documents(
            ["first chunk", "second chunk"],
            [[0.1, 0.2], [0.3, 0.4]],
            [{"source": "a.txt"}, {"source": "b.txt"}],
        )

        request = urlopen_mock.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.supabase.co/rest/v1/documents")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Apikey"), "test-key")
        self.assertEqual(
            json.loads(request.data),
            [
                {
                    "content": "first chunk",
                    "embedding": [0.1, 0.2],
                    "metadata": {"source": "a.txt"},
                },
                {
                    "content": "second chunk",
                    "embedding": [0.3, 0.4],
                    "metadata": {"source": "b.txt"},
                },
            ],
        )
        self.assertEqual(result, [{"id": 1}, {"id": 2}])

    @patch("src.lib.rag.vector_store.urlopen")
    def test_search_calls_rpc_with_threshold_and_filter(self, urlopen_mock):
        urlopen_mock.return_value = _response(
            [{"content": "matching chunk", "similarity": 0.9}]
        )

        results = self.store.search(
            [0.5, 0.5],
            match_count=3,
            match_threshold=0.7,
            metadata_filter={"course": "math"},
        )

        request = urlopen_mock.call_args.args[0]
        self.assertEqual(
            request.full_url,
            "https://example.supabase.co/rest/v1/rpc/match_documents",
        )
        self.assertEqual(
            json.loads(request.data),
            {
                "query_embedding": [0.5, 0.5],
                "match_count": 3,
                "match_threshold": 0.7,
                "filter": {"course": "math"},
            },
        )
        self.assertEqual(results[0]["similarity"], 0.9)

    @patch("src.lib.rag.vector_store.urlopen")
    def test_rejects_bad_dimensions_without_requesting_supabase(self, urlopen_mock):
        with self.assertRaisesRegex(ValueError, "2 dimensions"):
            self.store.insert_documents(["chunk"], [[1.0]])
        with self.assertRaisesRegex(ValueError, "positive integer"):
            self.store.search([1.0, 0.0], match_count=0)

        urlopen_mock.assert_not_called()

    @patch.dict("os.environ", {}, clear=True)
    def test_requires_project_url_and_api_key(self):
        with self.assertRaisesRegex(ValueError, "SUPABASE_URL"):
            SupabaseVectorStore()


if __name__ == "__main__":
    unittest.main()
