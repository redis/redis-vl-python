
*****
Query
*****

Query classes in RedisVL provide a structured way to define simple or complex
queries for different use cases. Each query class wraps the ``redis-py`` Query module
https://github.com/redis/redis-py/blob/master/redis/commands/search/query.py with extended functionality for ease-of-use.


VectorQuery
===========

.. currentmodule:: redisvl.query


.. autoclass:: VectorQuery
   :members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: add_filter,get_args,highlight,return_field,summarize

.. note::
   **Runtime Parameters for Performance Tuning**

   VectorQuery supports runtime parameters for HNSW and SVS-VAMANA indexes that can be adjusted at query time without rebuilding the index:

   **HNSW Parameters:**

   - ``ef_runtime``: Controls search accuracy (higher = better recall, slower search)

   **SVS-VAMANA Parameters:**

   - ``search_window_size``: Size of search window for KNN searches
   - ``use_search_history``: Whether to use search buffer (OFF/ON/AUTO)
   - ``search_buffer_capacity``: Tuning parameter for 2-level compression

   Example with HNSW runtime parameters:

   .. code-block:: python

      from redisvl.query import VectorQuery

      query = VectorQuery(
          vector=[0.1, 0.2, 0.3],
          vector_field_name="embedding",
          num_results=10,
          ef_runtime=150  # Higher for better recall
      )

   Example with SVS-VAMANA runtime parameters:

   .. code-block:: python

      query = VectorQuery(
          vector=[0.1, 0.2, 0.3],
          vector_field_name="embedding",
          num_results=10,
          search_window_size=20,
          use_search_history='ON',
          search_buffer_capacity=30
      )

.. note::
   **Oversample-and-rescore**

   ``oversample`` asks the index for ``ceil(num_results * oversample)``
   candidates, returns each candidate's stored vector in the same reply, and
   re-ranks them client-side by exact distance before keeping the best
   ``num_results``. The rescored ``vector_distance`` uses the index's own
   definitions (COSINE ``1 - cos``, L2 squared Euclidean, IP ``1 - dot``), so
   thresholds keep their meaning. It recovers recall lost to a compressed
   SVS-VAMANA index with no schema change, because the stored field still holds
   the vector that was written. For an index whose vector field is ``int8``,
   ``uint8``, ``float16`` or ``bfloat16``, name an unindexed full-precision copy
   with ``rescore_field`` (and ``rescore_dtype`` if it is not float32), and pass
   the full-precision query as ``rescore_vector`` when the search vector is a
   quantised encoding. A rescoring query cannot be paginated or sorted by
   another field, and rescoring hash-stored vectors needs a client without
   ``decode_responses=True``. A multi-value JSON vector path such as
   ``$.vectors[*]`` needs ``dialect=3``, because below it ``RETURN`` gives back
   only the first vector of each document.

   .. code-block:: python

      query = VectorQuery(
          vector=[0.1, 0.2, 0.3],
          vector_field_name="embedding",
          num_results=10,
          oversample=4,            # fetch 40 candidates, keep the best 10
          search_window_size=40,   # SVS-VAMANA: at least the candidate count
      )


VectorRangeQuery
================


.. currentmodule:: redisvl.query


.. autoclass:: VectorRangeQuery
   :members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: add_filter,get_args,highlight,return_field,summarize

.. note::
   **Runtime Parameters for Range Queries**

   VectorRangeQuery supports runtime parameters for controlling range search behavior:

   **HNSW & SVS-VAMANA Parameters:**

   - ``epsilon``: Range search approximation factor (default: 0.01)

   **SVS-VAMANA Parameters:**

   - ``search_window_size``: Size of search window
   - ``use_search_history``: Whether to use search buffer (OFF/ON/AUTO)
   - ``search_buffer_capacity``: Tuning parameter for 2-level compression

   Example:

   .. code-block:: python

      from redisvl.query import VectorRangeQuery

      query = VectorRangeQuery(
          vector=[0.1, 0.2, 0.3],
          vector_field_name="embedding",
          distance_threshold=0.3,
          epsilon=0.05,              # Approximation factor
          search_window_size=20,     # SVS-VAMANA only
          use_search_history='AUTO'  # SVS-VAMANA only
      )

AggregateHybridQuery
====================


.. currentmodule:: redisvl.query


.. autoclass:: AggregateHybridQuery
   :members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: add_filter,get_args,highlight,return_field,summarize

.. note::
   The ``stopwords`` parameter in :class:`AggregateHybridQuery` (and :class:`HybridQuery`) controls query-time stopword filtering (client-side).
   For index-level stopwords configuration (server-side), see :class:`redisvl.schema.IndexInfo.stopwords`.
   Using query-time stopwords with index-level ``STOPWORDS 0`` is counterproductive.

.. note::
   :class:`HybridQuery` and :class:`AggregateHybridQuery` apply linear combination inconsistently. :class:`HybridQuery` uses ``linear_alpha`` to weight the text score, while :class:`AggregateHybridQuery` uses ``alpha`` to weight the vector score. When switching between the two classes, take care to revise your ``alpha`` setting.

.. note::
   **Runtime Parameters for Hybrid Queries**

   **Important:** AggregateHybridQuery uses FT.AGGREGATE commands which do NOT support runtime parameters.
   Runtime parameters (``ef_runtime``, ``search_window_size``, ``use_search_history``, ``search_buffer_capacity``)
   are only supported with FT.SEARCH commands.

   For runtime parameter support, use :class:`HybridQuery`, :class:`VectorQuery`, or :class:`VectorRangeQuery` instead of AggregateHybridQuery.

   Example with HybridQuery (supports runtime parameters):

   .. code-block:: python

      from redisvl.query import HybridQuery

      query = HybridQuery(
          text="query string",
          text_field_name="description",
          vector=[0.1, 0.2, 0.3],
          vector_field_name="embedding",
          vector_search_method="KNN",
          knn_ef_runtime=150,  # Runtime parameters work with HybridQuery
          return_fields=["description"],
          num_results=10,
      )

HybridQuery
================


.. currentmodule:: redisvl.query.hybrid


.. autoclass:: HybridQuery
   :members:
   :inherited-members:
   :show-inheritance:

.. note::
   The ``stopwords`` parameter in :class:`HybridQuery` (and :class:`AggregateHybridQuery`) controls query-time stopword filtering (client-side).
   For index-level stopwords configuration (server-side), see :class:`redisvl.schema.IndexInfo.stopwords`.
   Using query-time stopwords with index-level ``STOPWORDS 0`` is counterproductive.

.. note::
   :class:`HybridQuery` and :class:`AggregateHybridQuery` apply linear combination inconsistently. :class:`HybridQuery` uses ``linear_alpha`` to weight the text score, while :class:`AggregateHybridQuery` uses ``alpha`` to weight the vector score. When switching between the two classes, take care to revise your ``alpha`` setting.

TextQuery
================


.. currentmodule:: redisvl.query


.. autoclass:: TextQuery
   :members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: add_filter,get_args,highlight,return_field,summarize

.. note::
   The ``stopwords`` parameter in :class:`TextQuery` controls query-time stopword filtering (client-side).
   For index-level stopwords configuration (server-side), see :class:`redisvl.schema.IndexInfo.stopwords`.
   Using query-time stopwords with index-level ``STOPWORDS 0`` is counterproductive.


FilterQuery
===========


.. currentmodule:: redisvl.query


.. autoclass:: FilterQuery
   :members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: add_filter,get_args,highlight,return_field,summarize



CountQuery
==========

.. currentmodule:: redisvl.query


.. autoclass:: CountQuery
   :members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: add_filter,get_args,highlight,return_field,summarize



MultiVectorQuery
================

.. currentmodule:: redisvl.query


.. autoclass:: MultiVectorQuery
   :members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: add_filter,get_args,highlight,return_field,summarize


SQLQuery
========

.. currentmodule:: redisvl.query


.. autoclass:: SQLQuery
   :members:
   :show-inheritance:

.. note::
   SQLQuery requires the optional ``sql-redis`` package. Install with:
   ``pip install redisvl[sql-redis]``

.. note::
   SQLQuery translates SQL SELECT statements into Redis FT.SEARCH or FT.AGGREGATE commands.
   The SQL syntax supports WHERE clauses, field selection, ordering, and parameterized queries
   for vector similarity searches.

.. note::
   SQLQuery accepts a ``sql_redis_options`` dictionary that is passed through to
   ``sql-redis`` executor creation. The most common option is
   ``schema_cache_strategy``:

   - ``"lazy"`` (default) loads schemas on demand, which keeps one-off or
     narrow queries cheaper.
   - ``"load_all"`` eagerly loads all schemas up front, which can help when
     running many SQL queries across many indexes.

.. note::
   SQLQuery supports hybrid search via ``hybrid_vector_search(cosine_distance(...), fulltext(...), rrf())``, which translates to a native Redis ``FT.HYBRID`` command
   fusing a text and a vector query server-side. This is the SQL front-end to
   :class:`HybridQuery` and requires ``sql-redis >= 0.7.0``, Redis 8.4+, and
   redis-py >= 7.1.0.
