.. meta::
   :description: API reference for RedisVL exceptions: which error each operation raises and how to handle it.

***********
Exceptions
***********

.. currentmodule:: redisvl.exceptions

RedisVL defines its custom exceptions in ``redisvl.exceptions``. Every one of them
inherits from :class:`RedisVLError`, so catching that single base class is enough to
handle any error the core index and query APIs raise on their own behalf. Catch the
more specific subclasses when you want to react differently to, for example, a
schema validation failure than to a Redis connection problem. (The MCP integration
defines its own ``redisvl.mcp.errors.RedisVLMCPError``, which is outside this
hierarchy.)

.. code-block:: text

    Exception
    └── RedisVLError
        ├── RedisSearchError
        ├── SchemaValidationError
        ├── QueryValidationError
        ├── PartialDeletionError
        └── RedisModuleVersionError

.. note::

   Exceptions raised by the underlying ``redis-py`` client, such as
   ``redis.exceptions.ConnectionError``, are not part of this hierarchy. Where
   RedisVL performs an index or search operation on your behalf it wraps those
   errors in a :class:`RedisSearchError` and chains the original exception, so the
   underlying cause is still available on ``__cause__``. Constructor and argument
   validation raises standard Python exceptions instead: for example,
   ``VectorQuery(..., ef_runtime=-1)`` raises ``ValueError`` at construction time,
   before any ``try`` block around the query run is entered.

.. note::

   Some failures are logged rather than raised. On Redis Cluster, ``drop_keys()``,
   ``drop_by_filter()`` and ``clear()`` remove keys one at a time and a per-key
   failure is logged so one unreachable slot does not abort the batch. There is no
   exception to catch in that case: check the returned count, or
   ``BulkResult.completed`` for the bulk operations. The exception is a caller that
   keeps its own mirror of the keyspace — :class:`SemanticRouter` persists a route
   config — which reconciles that mirror and then raises
   :class:`PartialDeletionError` so the partial deletion cannot go unnoticed.


When each error is raised
=========================

.. list-table::
   :widths: 28 42 30
   :header-rows: 1

   * - Exception
     - Raised when
     - Typical entry points
   * - :class:`SchemaValidationError`
     - An object does not match the index schema. Only raised when the index was
       created with ``validate_on_load=True``.
     - ``load()``
   * - :class:`QueryValidationError`
     - A query is not valid for the index it targets, for example setting
       ``ef_runtime`` on a vector field that uses the ``flat`` algorithm.
     - ``query()``
   * - :class:`RedisSearchError`
     - An index or search operation fails, including errors returned by Redis
       itself.
     - ``create()``, ``exists()``, ``delete()``, ``search()``, ``aggregate()``
   * - :class:`PartialDeletionError`
     - Some keys could not be removed from Redis, and the caller keeps its own
       record of them. RedisVL reconciles and persists that record first, so a
       retry targets exactly what is left. Practically cluster-only.
     - ``SemanticRouter.remove_route()``,
       ``SemanticRouter.delete_route_references()``
   * - :class:`RedisModuleVersionError`
     - The connected Redis or Redis Search version does not support a requested
       feature, such as an ``svs-vamana`` vector field.
     - ``create()``
   * - :class:`RedisVLError`
     - A load operation fails for a reason not covered by a more specific error.
       Also the base class for everything above.
     - ``load()``

All of the above apply equally to :class:`~redisvl.index.SearchIndex` and
:class:`~redisvl.index.AsyncSearchIndex`.


Handling errors
===============

Validating data on load
-----------------------

Schema validation is off by default. Pass ``validate_on_load=True`` to have RedisVL
check each object against the index schema before writing it, and raise
:class:`SchemaValidationError` on the first object that does not match.

.. code-block:: python

    from redisvl.index import SearchIndex
    from redisvl.exceptions import SchemaValidationError

    index = SearchIndex.from_yaml(
        "schema.yaml",
        redis_url="redis://localhost:6379",
        validate_on_load=True,
    )

    try:
        index.load(data)
    except SchemaValidationError as e:
        # The message identifies the offending object by its position in the
        # input and describes which field failed and why.
        print(f"Invalid record: {e}")

The error message reports the index of the object within the batch you passed, so a
failure part way through a large load still points at a specific record.

Handling query failures
-----------------------

:class:`QueryValidationError` signals a query that cannot run against this index. It
is a programming error rather than a transient one, so it is usually worth failing
loudly instead of retrying.

.. code-block:: python

    from redisvl.query import VectorQuery
    from redisvl.exceptions import QueryValidationError

    query = VectorQuery(
        vector=[0.1, 0.2, 0.3],
        vector_field_name="embedding",
        return_fields=["title"],
        ef_runtime=50,  # only supported by the 'hnsw' algorithm
    )

    try:
        results = index.query(query)
    except QueryValidationError as e:
        print(f"Query rejected: {e}")

Separating configuration problems from Redis problems
-----------------------------------------------------

:class:`RedisModuleVersionError` is a subclass of :class:`RedisVLError`, not of
:class:`RedisSearchError`, so ordering the ``except`` clauses lets you distinguish an
unsupported feature from a genuine Redis failure.

.. code-block:: python

    from redisvl.exceptions import RedisModuleVersionError, RedisSearchError

    try:
        index.create(overwrite=True)
    except RedisModuleVersionError as e:
        # The deployment does not support the requested feature, for example an
        # 'svs-vamana' field on a Redis version without a new enough Redis Search.
        print(f"Unsupported by this Redis deployment: {e}")
    except RedisSearchError as e:
        # Something went wrong talking to Redis, or the index definition was
        # rejected. The original redis-py exception is available as e.__cause__.
        print(f"Index creation failed: {e}")

Insufficient permissions usually arrive as :class:`RedisSearchError` as well.
``create()`` checks whether the index already exists before doing anything, so a
credential that cannot run ``FT.INFO`` fails at that check rather than at
``FT.CREATE``, with the chained ``redis.exceptions.NoPermissionError`` on
``e.__cause__`` naming the denied command. The same applies to an existing index whose
key prefix falls outside the credential's key patterns; for an index that does not exist
yet, the check simply reports it as absent and ``create()`` proceeds.

``listall()`` is the exception: it issues ``FT._LIST`` directly, so a permission failure
there raises ``redis.exceptions.NoPermissionError`` itself rather than a wrapped
:class:`RedisSearchError`. See :doc:`/user_guide/installation` for the ACL categories
RedisVL needs.

When the credential genuinely cannot run ``FT.INFO``, this error is not something to
handle: construct the extension with ``create_index=False`` instead, which skips the
existence check entirely. See :doc:`/user_guide/installation`.

Telling "the index is missing" apart from other failures
--------------------------------------------------------

Redis Search reports an absent index as an ordinary error reply rather than a distinct
type, and the wording has changed between versions -- older releases say ``Unknown index
name``, Redis 8.6 and earlier say ``<name>: no such index``, and Redis 8.8 introduced
``SEARCH_INDEX_NOT_FOUND Index not found: <name>``. Matching the message couples your code
to one of those wordings.

:meth:`~redisvl.index.SearchIndex.exists` makes the distinction without reading the
message, which is the reason to prefer it over catching errors from
:meth:`~redisvl.index.SearchIndex.info`. redis-py raises a plain ``ResponseError`` for an
ordinary error reply, and a more specific exception for the replies that mean the check
itself failed, such as ``NoPermissionError``, ``BusyLoadingError`` or ``ClusterDownError``;
connection failures are not ``ResponseError`` at all. The exceptions are ``BUSY``, sent
while a script or function is running, and ``ERRCLUSTER``, which Redis Search sends on a
cluster whose topology is not yet initialized; redis-py leaves both as a plain
``ResponseError`` with the code leading the message. A server with Redis Search not loaded
at all answers with ``unknown command`` instead, which is checked for separately since
that phrase isn't a leading code. ``exists()`` returns ``False`` only for a plain
``ResponseError`` that is none of these, and re-raises everything else, so a permission,
connection, busy-server, cluster-startup, or missing-module failure is never reported as an
absent index.

.. code-block:: python

    # Prefer this
    if not index.exists():
        index.create()

    # over inspecting the error yourself, which couples your code to the
    # wording of a particular Redis version
    try:
        index.info()
    except RedisSearchError as e:
        if "no such index" in str(e):  # breaks on Redis 8.8
            index.create()

When you do need the distinction elsewhere, apply the same rule to ``e.__cause__``, the
original redis-py exception: a plain ``ResponseError`` that starts with neither ``BUSY`` nor
``ERRCLUSTER``, and doesn't contain ``unknown command``, means the index is absent, and
anything else means the check failed.

Catching everything
-------------------

When the calling code only needs to know that the operation failed, catch the base
class.

.. code-block:: python

    from redisvl.exceptions import RedisVLError

    try:
        index.load(data)
        results = index.query(query)
    except RedisVLError as e:
        logger.error("RedisVL operation failed: %s", e)
        raise

Because RedisVL chains the underlying exception when it wraps one, ``e.__cause__``
still holds the original ``redis-py`` error where there was one.


Exception classes
=================

RedisVLError
------------

.. autoclass:: RedisVLError
   :members:
   :show-inheritance:

RedisSearchError
----------------

.. autoclass:: RedisSearchError
   :members:
   :show-inheritance:

SchemaValidationError
---------------------

.. autoclass:: SchemaValidationError
   :members:
   :show-inheritance:

QueryValidationError
--------------------

.. autoclass:: QueryValidationError
   :members:
   :show-inheritance:

PartialDeletionError
--------------------

.. autoclass:: PartialDeletionError
   :members:
   :show-inheritance:

RedisModuleVersionError
-----------------------

.. autoclass:: RedisModuleVersionError
   :members:
   :show-inheritance:
