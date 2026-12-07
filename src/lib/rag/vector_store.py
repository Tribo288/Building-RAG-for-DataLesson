"""Supabase pgvector storage for document chunks and semantic search.

The configured table must contain ``content``, ``embedding`` and ``metadata``
columns. The RPC function must accept ``query_embedding``, ``match_count``,
``match_threshold`` and ``filter`` arguments and return matching rows. Keep
this client on the backend; service-role keys bypass row-level security.
"""

import json
import math
import os
import re
from typing import Dict, List, Mapping, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


_DEFAULT_TABLE = "documents"
_DEFAULT_MATCH_FUNCTION = "match_documents"


class SupabaseVectorStore:
    """Insert chunk embeddings and search them through a Supabase RPC function."""

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        table: str = _DEFAULT_TABLE,
        match_function: str = _DEFAULT_MATCH_FUNCTION,
        embedding_dimension: int = 768,
        timeout: float = 15.0,
    ) -> None:
        resolved_url = url if url is not None else os.getenv("SUPABASE_URL")
        resolved_key = api_key
        if resolved_key is None:
            resolved_key = (
                os.getenv("SUPABASE_KEY")
                or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
                or os.getenv("SUPABASE_ANON_KEY")
            )
        if not isinstance(resolved_url, str) or not resolved_url.strip():
            raise ValueError("Set SUPABASE_URL or pass url")
        if not isinstance(resolved_key, str) or not resolved_key.strip():
            raise ValueError("Set SUPABASE_KEY or pass api_key")

        parsed_url = urlsplit(resolved_url.strip())
        if (
            parsed_url.scheme not in ("http", "https")
            or not parsed_url.netloc
            or parsed_url.query
            or parsed_url.fragment
        ):
            raise ValueError("url must be a Supabase HTTP(S) project URL")
        if not isinstance(table, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
            raise ValueError("table must be a valid unquoted SQL identifier")
        if not isinstance(match_function, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", match_function
        ):
            raise ValueError("match_function must be a valid unquoted SQL identifier")
        if (
            not isinstance(embedding_dimension, int)
            or isinstance(embedding_dimension, bool)
            or embedding_dimension <= 0
        ):
            raise ValueError("embedding_dimension must be a positive integer")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a finite number greater than zero")

        self.url = resolved_url.strip().rstrip("/")
        self.api_key = resolved_key
        self.table = table
        self.match_function = match_function
        self.embedding_dimension = embedding_dimension
        self.timeout = float(timeout)

    def insert_documents(
        self,
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Optional[Sequence[Mapping[str, object]]] = None,
    ) -> List[Dict[str, object]]:
        """Insert text chunks, their vectors, and optional per-chunk metadata."""
        if isinstance(texts, (str, bytes)) or isinstance(embeddings, (str, bytes)):
            raise TypeError("texts and embeddings must be sequences, not strings")
        text_list = list(texts)
        vector_list = list(embeddings)
        if len(text_list) != len(vector_list):
            raise ValueError("texts and embeddings must have the same length")
        if metadatas is None:
            metadata_list: List[Mapping[str, object]] = [{} for _ in text_list]
        else:
            if isinstance(metadatas, (str, bytes)):
                raise TypeError("metadatas must be a sequence of mappings")
            metadata_list = list(metadatas)
            if len(metadata_list) != len(text_list):
                raise ValueError("metadatas must have the same length as texts")
        if not text_list:
            return []

        rows: List[Dict[str, object]] = []
        for index, (text, embedding, metadata) in enumerate(
            zip(text_list, vector_list, metadata_list)
        ):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"text at index {index} must be a non-empty string")
            vector = self._validate_embedding(embedding, index)
            if not isinstance(metadata, Mapping):
                raise TypeError(f"metadata at index {index} must be a mapping")
            rows.append(
                {
                    "content": text,
                    "embedding": vector,
                    "metadata": dict(metadata),
                }
            )

        result = self._request(
            f"/rest/v1/{self.table}",
            method="POST",
            payload=rows,
            prefer_representation=True,
        )
        if not isinstance(result, list) or any(not isinstance(row, dict) for row in result):
            raise RuntimeError("Supabase insert returned an unexpected response")
        return result

    def search(
        self,
        query_embedding: Sequence[float],
        match_count: int = 5,
        match_threshold: float = 0.0,
        metadata_filter: Optional[Mapping[str, object]] = None,
    ) -> List[Dict[str, object]]:
        """Return the closest matching chunks from the configured RPC function."""
        if (
            not isinstance(match_count, int)
            or isinstance(match_count, bool)
            or match_count <= 0
        ):
            raise ValueError("match_count must be a positive integer")
        if (
            isinstance(match_threshold, bool)
            or not isinstance(match_threshold, (int, float))
            or not math.isfinite(match_threshold)
        ):
            raise ValueError("match_threshold must be a finite number")
        if metadata_filter is not None and not isinstance(metadata_filter, Mapping):
            raise TypeError("metadata_filter must be a mapping")

        payload = {
            "query_embedding": self._validate_embedding(query_embedding, 0),
            "match_count": match_count,
            "match_threshold": float(match_threshold),
            "filter": dict(metadata_filter) if metadata_filter is not None else {},
        }
        result = self._request(
            f"/rest/v1/rpc/{self.match_function}",
            method="POST",
            payload=payload,
        )
        if not isinstance(result, list) or any(not isinstance(row, dict) for row in result):
            raise RuntimeError("Supabase search returned an unexpected response")
        return result

    def _validate_embedding(self, embedding: Sequence[float], index: int) -> List[float]:
        if isinstance(embedding, (str, bytes)):
            raise TypeError(f"embedding at index {index} must be a sequence of numbers")
        values = list(embedding)
        if len(values) != self.embedding_dimension:
            raise ValueError(
                f"embedding at index {index} must have "
                f"{self.embedding_dimension} dimensions"
            )
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in values
        ):
            raise ValueError(f"embedding at index {index} contains a non-numeric value")
        vector = [float(value) for value in values]
        if not all(math.isfinite(value) for value in vector):
            raise ValueError(f"embedding at index {index} contains a non-finite value")
        return vector

    def _request(
        self,
        path: str,
        method: str,
        payload: object,
        prefer_representation: bool = False,
    ) -> object:
        headers = {
            "apikey": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if prefer_representation:
            headers["Prefer"] = "return=representation"
        request = Request(
            f"{self.url}{path}",
            data=json.dumps(payload, allow_nan=False).encode("utf-8"),
            headers=headers,
            method=method,
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read()
        except HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Supabase request returned HTTP {error.code}: {details}"
            ) from error
        except URLError as error:
            raise RuntimeError(
                f"Could not connect to Supabase: {error.reason}"
            ) from error

        if not body:
            return []
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError("Supabase returned an invalid JSON response") from error
