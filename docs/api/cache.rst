*********
LLM Cache
*********

SemanticCache
=============

.. _semantic_cache_api:

.. currentmodule:: redisvl.extensions.cache.llm

.. autoclass:: SemanticCache
   :show-inheritance:
   :members:
   :inherited-members:


LangCacheSemanticCache
======================

.. _langcache_semantic_cache_api:

.. currentmodule:: redisvl.extensions.cache.llm

.. note::
    ``LangCacheSemanticCache`` is **deprecated**. The Redis LangCache service is
    approaching end of life, and this class will be removed in a future
    release. For a managed replacement, use `Redis Iris Playbooks
    <https://redis.io/agent-playbooks/>`_ through the `redis-iris
    <https://pypi.org/project/redis-iris/>`_ SDK. To run the cache yourself,
    use :class:`SemanticCache` with a Redis 8 database.

.. autoclass:: LangCacheSemanticCache
   :show-inheritance:
   :members:
   :inherited-members:


Cache Schema Classes
====================

CacheEntry
----------

.. _cache_entry_api:

.. currentmodule:: redisvl.extensions.cache.llm.schema

.. autoclass:: CacheEntry
   :members:
   :show-inheritance:

CacheHit
--------

.. _cache_hit_api:

.. currentmodule:: redisvl.extensions.cache.llm.schema

.. autoclass:: CacheHit
   :members:
   :show-inheritance:


****************
Embeddings Cache
****************

EmbeddingsCache
===============

.. _embeddings_cache_api:

.. currentmodule:: redisvl.extensions.cache.embeddings

.. autoclass:: EmbeddingsCache
   :show-inheritance:
   :members:
   :inherited-members:
