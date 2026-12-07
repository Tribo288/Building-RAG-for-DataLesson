"""Gemini text embeddings for document ingestion and retrieval."""

import json
import math
import os
import re
from typing import Dict, List, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_DEFAULT_MODEL = "gemini-embedding-001"
_MAX_BATCH_SIZE = 100


class GeminiEmbeddings:
    """Create Gemini embeddings using the standard-library HTTP client.

    The default vector size is 768. Configure the Supabase pgvector column with
    the same dimension, and use this same model/dimension for documents and queries.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = _DEFAULT_MODEL,
        output_dimensionality: int = 768,
        batch_size: int = _MAX_BATCH_SIZE,
        timeout: float = 30.0,
    ) -> None:
        resolved_api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        if not isinstance(resolved_api_key, str) or not resolved_api_key.strip():
            raise ValueError("Set the GEMINI_API_KEY environment variable or pass api_key")
        self.api_key = resolved_api_key
        if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", model):
            raise ValueError("model must be a non-empty Gemini model identifier")
        if (
            not isinstance(output_dimensionality, int)
            or isinstance(output_dimensionality, bool)
            or not 1 <= output_dimensionality <= 3072
        ):
            raise ValueError("output_dimensionality must be an integer from 1 to 3072")
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or not 1 <= batch_size <= _MAX_BATCH_SIZE
        ):
            raise ValueError(f"batch_size must be an integer from 1 to {_MAX_BATCH_SIZE}")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a finite number greater than zero")

        self.model = model
        self.output_dimensionality = output_dimensionality
        self.batch_size = batch_size
        self.timeout = timeout

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed document chunks with Gemini's retrieval-document task type."""
        return self._embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, query: str) -> List[float]:
        """Embed one search query with Gemini's retrieval-query task type."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        return self._embed_texts([query], task_type="RETRIEVAL_QUERY")[0]

    def _embed_texts(
        self,
        texts: Sequence[str],
        task_type: str,
    ) -> List[List[float]]:
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of strings, not a single string")

        text_list = list(texts)
        if any(not isinstance(text, str) or not text.strip() for text in text_list):
            raise ValueError("every text to embed must be a non-empty string")
        if not text_list:
            return []

        embeddings: List[List[float]] = []
        for start in range(0, len(text_list), self.batch_size):
            batch = text_list[start : start + self.batch_size]
            embeddings.extend(self._embed_batch(batch, task_type))
        return embeddings

    def _embed_batch(self, texts: Sequence[str], task_type: str) -> List[List[float]]:
        model_resource = f"models/{self.model}"
        payload: Dict[str, object] = {
            "requests": [
                {
                    "model": model_resource,
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type,
                    "outputDimensionality": self.output_dimensionality,
                }
                for text in texts
            ]
        }
        url = f"{_API_BASE_URL}/{quote(self.model, safe='')}:batchEmbedContents"
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Gemini embedding API returned HTTP {error.code}: {details}"
            ) from error
        except URLError as error:
            raise RuntimeError(
                f"Could not connect to Gemini embedding API: {error.reason}"
            ) from error

        if not isinstance(result, dict):
            raise RuntimeError("Gemini returned an invalid embedding response")
        items = result.get("embeddings")
        if not isinstance(items, list) or len(items) != len(texts):
            raise RuntimeError("Gemini returned an unexpected number of embeddings")

        return [self._validated_vector(item, index) for index, item in enumerate(items)]

    def _validated_vector(self, item: object, index: int) -> List[float]:
        if not isinstance(item, dict):
            raise RuntimeError(f"Gemini returned an invalid embedding at batch index {index}")
        values = item.get("values")
        if not isinstance(values, list) or len(values) != self.output_dimensionality:
            raise RuntimeError(
                f"Gemini returned an embedding with an unexpected dimension at batch index {index}"
            )

        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in values
        ):
            raise RuntimeError(
                f"Gemini returned a non-numeric embedding at batch index {index}"
            )
        vector = [float(value) for value in values]

        if not all(math.isfinite(value) for value in vector):
            raise RuntimeError(
                f"Gemini returned a non-finite embedding value at batch index {index}"
            )

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            raise RuntimeError(f"Gemini returned a zero-length embedding at batch index {index}")
        return [value / norm for value in vector]
