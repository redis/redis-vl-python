# How-To Guides

How-to guides are **task-oriented** recipes that help you accomplish specific goals. Each guide focuses on solving a particular problem and can be completed independently.

::::{grid} 2
:gutter: 3

:::{grid-item-card} 🤖 LLM Extensions

- [Cache LLM Responses](../03_llmcache.ipynb): semantic caching to reduce costs and latency
- [Use LangCache as the LLM cache](../13_langcache_semantic_cache.ipynb): managed cache service with LangCache (deprecated)
- [Manage LLM Message History](../07_message_history.ipynb): persistent chat history with relevancy retrieval
- [Route Queries with SemanticRouter](../08_semantic_router.ipynb): classify intents and route queries
- [Observe the Semantic Cache with OpenTelemetry](observability.md): traces, hit rate and match distances for threshold tuning
- [Tune the Semantic Cache with Telemetry](../15_semantic_cache_observability.ipynb): hands-on notebook that reads a cache's traces and metrics, with a local Grafana stack
:::

:::{grid-item-card} 🔍 Querying

- [Query and Filter Data](../02_complex_filtering.ipynb): combine tag, numeric, geo, and text filters
- [Use Advanced Query Types](../11_advanced_queries.ipynb): hybrid, multi-vector, range, and text queries
- [Write SQL Queries for Redis](../12_sql_to_redis_queries.ipynb): translate SQL to Redis query syntax
:::

:::{grid-item-card} 🧮 Embeddings

- [Create Embeddings with Vectorizers](../04_vectorizers.ipynb): OpenAI, Cohere, HuggingFace, and more
- [Cache Embeddings](../10_embeddings_cache.ipynb): reduce costs by caching embedding vectors
:::

:::{grid-item-card} ⚡ Optimization

- [Rerank Search Results](../06_rerankers.ipynb): improve relevance with cross-encoders and rerankers
- [Optimize Indexes with SVS-VAMANA](../09_svs_vamana.ipynb): graph-based vector search with compression
:::

:::{grid-item-card} 💾 Storage

- [Choose a Storage Type](../05_hash_vs_json.ipynb): Hash vs JSON formats and nested data
- [Migrate an Index](migrate-indexes.md): use the migrator helper, wizard, plan, apply, and validate workflow
- [Migrate an Index: Quantization, Resume, Backup, Wizard](../14_index_migration.ipynb): hands-on notebook for vector quantization with crash-safe resume, rollback, and wizard flow
:::

:::{grid-item-card} 💻 CLI Operations

- [Manage Indices with the CLI](../cli.ipynb): create, inspect, and delete indices from your terminal
- [Run RedisVL MCP](mcp.md): expose an existing Redis index to MCP clients
- [Authenticate RedisVL MCP](mcp_authentication.md): require JWT bearer tokens and gate read vs write
- [Serve an Index over MCP](../15_mcp.ipynb): hands-on notebook for the search and upsert tools and a Google ADK agent
:::

::::

## Quick Reference

| I want to... | Guide |
|--------------|-------|
| Cache LLM responses | [Cache LLM Responses](../03_llmcache.ipynb) |
| Use LangCache (managed, deprecated) for LLM caching | [Use LangCache as the LLM cache](../13_langcache_semantic_cache.ipynb) |
| Store chat history | [Manage LLM Message History](../07_message_history.ipynb) |
| Route queries by intent | [Route Queries with SemanticRouter](../08_semantic_router.ipynb) |
| Monitor cache hit rate and tune the threshold | [Observe the Semantic Cache with OpenTelemetry](observability.md) |
| Try cache telemetry and a starter dashboard locally | [Tune the Semantic Cache with Telemetry](../15_semantic_cache_observability.ipynb) |
| Filter results by multiple criteria | [Query and Filter Data](../02_complex_filtering.ipynb) |
| Use hybrid or multi-vector queries | [Use Advanced Query Types](../11_advanced_queries.ipynb) |
| Translate SQL to Redis | [Write SQL Queries for Redis](../12_sql_to_redis_queries.ipynb) |
| Choose an embedding model | [Create Embeddings with Vectorizers](../04_vectorizers.ipynb) |
| Speed up embedding generation | [Cache Embeddings](../10_embeddings_cache.ipynb) |
| Improve search accuracy | [Rerank Search Results](../06_rerankers.ipynb) |
| Optimize index performance | [Optimize Indexes with SVS-VAMANA](../09_svs_vamana.ipynb) |
| Decide on storage format | [Choose a Storage Type](../05_hash_vs_json.ipynb) |
| Manage indices from terminal | [Manage Indices with the CLI](../cli.ipynb) |
| Expose an index through MCP | [Run RedisVL MCP](mcp.md) |
| Authenticate the MCP server | [Authenticate RedisVL MCP](mcp_authentication.md) |
| Run a hands-on MCP notebook with search, upsert, and an ADK agent | [Serve an Index over MCP](../15_mcp.ipynb) |
| Plan and run a supported index migration | [Migrate an Index](migrate-indexes.md) |
| Quantize vectors with resume, rollback, and the wizard | [Migrate an Index: Quantization, Resume, Backup, Wizard](../14_index_migration.ipynb) |

```{toctree}
:hidden:

Cache LLM Responses <../03_llmcache>
Use LangCache as the LLM cache <../13_langcache_semantic_cache>
Manage LLM Message History <../07_message_history>
Route Queries with SemanticRouter <../08_semantic_router>
Observe the Semantic Cache with OpenTelemetry <observability>
Tune the Semantic Cache with Telemetry <../15_semantic_cache_observability>
Query and Filter Data <../02_complex_filtering>
Create Embeddings with Vectorizers <../04_vectorizers>
Choose a Storage Type <../05_hash_vs_json>
Rerank Search Results <../06_rerankers>
Optimize Indexes with SVS-VAMANA <../09_svs_vamana>
Cache Embeddings <../10_embeddings_cache>
Use Advanced Query Types <../11_advanced_queries>
Write SQL Queries for Redis <../12_sql_to_redis_queries>
Run RedisVL MCP <mcp>
Authenticate RedisVL MCP <mcp_authentication>
Serve an Index over MCP <../15_mcp>
Migrate an Index <migrate-indexes>
Migrate an Index: Quantization, Resume, Backup, Wizard <../14_index_migration>
```
