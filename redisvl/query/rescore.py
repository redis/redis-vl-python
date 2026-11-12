"""Client-side rescoring for oversampled vector queries.

A rescoring :class:`~redisvl.query.VectorQuery` asks the index for more
candidates than it returns, with each candidate's stored vector in the same
reply. This module recomputes the exact distance for those candidates and keeps
the best ``num_results``. The distances use the Query Engine's own definitions,
so a rescored ``vector_distance`` is on the same scale as an unrescored one:

- ``COSINE``: ``1 - cos(a, b)``
- ``L2``: squared Euclidean distance
- ``IP``: ``1 - a . b``
"""

import json
from typing import TYPE_CHECKING, Any

from redisvl.schema.fields import VectorDistanceMetric
from redisvl.utils.utils import lazy_import

if TYPE_CHECKING:
    from redisvl.query.query import VectorQuery
    from redisvl.schema import IndexSchema

np = lazy_import("numpy")


def exact_distances(query_vector: Any, candidates: Any, metric: str) -> Any:
    """Return the exact distance from ``query_vector`` to each candidate row.

    Args:
        query_vector: A 1-D array-like query vector.
        candidates: A 2-D array-like of candidate vectors, one per row.
        metric (str): ``"COSINE"``, ``"L2"`` or ``"IP"``.

    Returns:
        numpy.ndarray: One float64 distance per candidate row.
    """
    q = np.asarray(query_vector, dtype=np.float64)
    c = np.asarray(candidates, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != q.shape[0]:
        raise ValueError(
            f"Rescore vectors have shape {c.shape}; expected (n, {q.shape[0]})"
        )
    metric = metric.upper()
    if metric == VectorDistanceMetric.L2.value:
        diff = c - q
        return np.einsum("ij,ij->i", diff, diff)
    dots = c @ q
    if metric == VectorDistanceMetric.IP.value:
        return 1.0 - dots
    if metric == VectorDistanceMetric.COSINE.value:
        norms = np.linalg.norm(c, axis=1) * np.linalg.norm(q)
        with np.errstate(divide="ignore", invalid="ignore"):
            cos = np.where(norms > 0, dots / norms, 0.0)
        return 1.0 - cos
    raise ValueError(f"Unsupported distance metric for rescoring: {metric}")


def _decode_vectors(
    raw: Any, is_json: bool, dtype: str, dims: int, doc_id: Any
) -> Any | None:
    """Decode one document's stored vector(s) into a 2-D float array.

    Returns None when the document carries no value for the field.
    """
    if raw is None:
        return None
    if is_json:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        value = json.loads(raw) if isinstance(raw, str) else raw
        arr = np.asarray(value, dtype=np.float64)
        # A single vector comes back as an array; under DIALECT 3 RETURN wraps
        # every result in an outer list, which also carries all the vectors of
        # a multi-value path such as $.vectors[*].
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(
                f"Rescore field for document {doc_id!r} is not a vector or a "
                "list of vectors"
            )
        return arr
    if isinstance(raw, str):
        raise TypeError(
            f"Rescore field for document {doc_id!r} came back as text, not bytes. "
            "Rescoring hash-stored vectors needs a client created without "
            "decode_responses=True."
        )
    if dtype == "bfloat16":
        from ml_dtypes import bfloat16

        flat = np.frombuffer(raw, dtype=bfloat16).astype(np.float64)
    else:
        flat = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    # A hash field holds exactly one vector, so any other length means the
    # bytes are being read with the wrong datatype.
    if flat.size != dims:
        raise ValueError(
            f"Rescore field for document {doc_id!r} holds {flat.size} {dtype} "
            f"values, not {dims}. Check rescore_dtype."
        )
    return flat.reshape(1, dims)


def _is_multi_value_path(path: str) -> bool:
    return path.startswith("$") and any(t in path for t in ("[*]", "..", "?(", ":"))


def _query_vector(query: "VectorQuery") -> Any:
    if query._rescore_vector is not None:
        return np.asarray(query._rescore_vector, dtype=np.float64)
    vector = query._vector
    if isinstance(vector, bytes):
        if query._dtype.lower() == "bfloat16":
            from ml_dtypes import bfloat16

            return np.frombuffer(vector, dtype=bfloat16).astype(np.float64)
        return np.frombuffer(vector, dtype=query._dtype.lower()).astype(np.float64)
    return np.asarray(vector, dtype=np.float64)


def rescore_documents(
    docs: list[Any], query: "VectorQuery", schema: "IndexSchema"
) -> tuple[list[Any], list[Any]]:
    """Re-rank oversampled candidates by exact distance and keep the top k.

    Args:
        docs: The redis-py ``Document`` objects from the oversampled search.
        query (VectorQuery): The rescoring query that produced them.
        schema (IndexSchema): The index schema, for the metric, datatype and
            storage type.

    Returns:
        A pair ``(kept, dropped_ids)``. ``kept`` holds at most
        ``query._num_results`` documents in ascending exact distance, with
        ``vector_distance`` replaced by the exact value when the query returns
        scores. ``dropped_ids`` lists candidates that came back with no fields
        at all, which happens when a document expires during a background
        search on Redis 8.8+.

    Raises:
        ValueError: If the query no longer returns its rescore field, returns
            no content, reads a multi-value JSON path below DIALECT 3, or a
            candidate that came back with other fields lacks the rescore field
            (for example a document written without its full-precision copy).
    """
    from redisvl.schema import StorageType

    field = schema.fields[query._vector_field_name]
    attrs = field.attrs
    metric = attrs.distance_metric.value  # type: ignore[union-attr]
    index_dtype = attrs.datatype.value.lower()  # type: ignore[union-attr]
    dims = attrs.dims  # type: ignore[union-attr]
    is_json = schema.index.storage_type == StorageType.JSON
    rescore_field = query.rescore_field
    if rescore_field is None or rescore_field not in query._return_fields:
        raise ValueError(
            f"The rescoring query no longer returns its rescore field "
            f"{rescore_field!r}. return_fields(..., skip_decode=...) replaces the "
            "returned fields, so call set_rescore() after it."
        )
    if getattr(query, "_no_content", False):
        raise ValueError(
            "A rescoring query needs each candidate's vector, so it cannot use "
            "no_content()."
        )
    if is_json:
        # An indexed field is returned by name, so check the path behind it.
        named = schema.fields.get(rescore_field)
        path = getattr(named, "path", None) or rescore_field
        if _is_multi_value_path(path) and query._dialect < 3:
            raise ValueError(
                f"Rescoring from the multi-value JSON path {path!r} needs "
                "dialect=3: below it, RETURN gives back only the first vector "
                "of each document."
            )
    if query.rescore_dtype is not None:
        dtype = query.rescore_dtype
    elif rescore_field == query._vector_field_name:
        dtype = index_dtype
    else:
        dtype = "float32"

    q = _query_vector(query)
    dropped: list[Any] = []
    candidates: list[tuple[float, int, Any]] = []
    for position, doc in enumerate(docs):
        raw = doc.__dict__.get(rescore_field)
        vectors = _decode_vectors(raw, is_json, dtype, dims, doc.id)
        if vectors is None:
            if set(doc.__dict__) - {"id", "payload"}:
                raise ValueError(
                    f"Document {doc.id!r} has no value for the rescore field "
                    f"{rescore_field!r}. Every document a rescoring query can "
                    "match must carry it."
                )
            # No fields at all: the document expired mid-search.
            dropped.append(doc.id)
            continue
        # A multi-vector JSON document is as close as its closest vector, which
        # is the rule the Query Engine applies to multi-value vector paths.
        distance = float(exact_distances(q, vectors, metric).min())
        candidates.append((distance, position, doc))

    # Position breaks ties, so equal distances keep the index's order.
    candidates.sort(key=lambda item: (item[0], item[1]))
    keep_score = query.DISTANCE_ID in query._return_fields
    kept = []
    for distance, _, doc in candidates[: query._num_results]:
        if keep_score:
            doc.__dict__[query.DISTANCE_ID] = repr(distance)
        if query._rescore_field_implicit:
            doc.__dict__.pop(rescore_field, None)
        kept.append(doc)
    return kept, dropped
