***********
Vector Sets
***********

Redis 8 vector sets are a native data type: one key holds elements, each with
a vector and an optional JSON object of attributes, searched with an HNSW graph
by the ``V*`` commands. RedisVL wraps them with their own classes, separate
from :class:`~redisvl.index.SearchIndex`, because the storage and query model
differs: one key per set, cosine similarity only, and a different filter
language. Vector sets are available on Redis Open Source 8.0+, and on Standard
databases in Redis Software and Redis Cloud. They are not available on
Active-Active databases.

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Class
     - Description
   * - :ref:`vectorset_api`
     - Synchronous client to load, query, update and delete one vector set.
   * - :ref:`asyncvectorset_api`
     - Async version of VectorSet.
   * - :ref:`vectorsetschema_api`
     - The key and write options (quantisation, reduction, graph settings) of a vector set.
   * - :ref:`vectorsetquery_api`
     - A similarity query, with optional filter, against a vector set.

.. _vectorset_api:

VectorSet
=========

.. currentmodule:: redisvl.index

.. autoclass:: VectorSet
   :members:
   :inherited-members:

.. _asyncvectorset_api:

AsyncVectorSet
==============

.. autoclass:: AsyncVectorSet
   :members:
   :inherited-members:

.. _vectorsetschema_api:

VectorSetSchema
===============

.. currentmodule:: redisvl.schema

.. autoclass:: VectorSetSchema
   :members: from_dict, from_yaml, to_dict, to_yaml

.. autoclass:: VectorSetQuantization
   :members:

.. _vectorsetquery_api:

VectorSetQuery
==============

.. currentmodule:: redisvl.query

.. autoclass:: VectorSetQuery
   :members: options, filter

Filters
=======

.. automodule:: redisvl.query.vector_set
   :no-members:

.. autofunction:: redisvl.query.vector_set.to_vector_set_filter

The translation, construct by construct:

.. list-table::
   :widths: 40 35 25
   :header-rows: 1

   * - RedisVL filter
     - Vector set expression
     - Notes
   * - ``Num("x") == 5`` and ``!=``, ``<``, ``<=``, ``>``, ``>=``
     - ``(.x == 5)`` and so on
     - Exact
   * - ``Num("x").between(a, b, inclusive=...)``
     - ``(.x >= a and .x <= b)``, with ``>``/``<`` per ``inclusive``
     - Exact
   * - ``Timestamp(...)`` comparisons and ranges
     - As ``Num``, on epoch seconds
     - The attribute must hold epoch seconds
   * - ``Tag("t") == "a"``, ``Text("t") == "a"``
     - ``(.t == "a")``
     - Case-sensitive string equality
   * - ``Tag("t") == ["a", "b"]``
     - ``(.t in ["a", "b"])``
     -
   * - ``Tag("t") != "a"``, ``Text("t") != "a"``
     - ``not (.t == "a")``
     - Excludes elements without ``t``
   * - Boolean attributes
     - ``Num("in_stock") == 1``
     - The server stores ``true`` and ``false`` as 1 and 0, so ``Tag(...) == "true"`` matches nothing
   * - ``&``, ``|``
     - ``and``, ``or``
     - An element missing any attribute in the expression never matches
   * - ``Tag %``, ``Text %``, ``Geo``, ``is_missing()``
     - Raises ``ValueError``
     - No equivalent
   * - A value containing both ``"`` and ``'``
     - Raises ``ValueError``
     - String literals have no escape syntax
   * - A plain string
     - Passed through unchanged
     - For native constructs such as ``'"a" in .tags'``
