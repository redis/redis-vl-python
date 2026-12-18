---
myst:
  html_meta:
    "description lang=en": |
      RedisVL extensions - semantic caching, embeddings caching, message history, and routing.
---

# Extensions

Extensions are opinionated, higher-level abstractions built on RedisVL's core primitives. Each extension encapsulates a common AI application pattern, managing its own Redis index internally and exposing a clean, purpose-specific API.

You don't need to understand schemas, indexes, or queries to use extensions—they handle that complexity for you.

## Choosing a Vectorizer

`SemanticCache`, `SemanticMessageHistory` and `SemanticRouter` embed text, so each needs a {doc}`vectorizer </concepts/utilities>`. Pass one explicitly:

```python
from redisvl.extensions.cache.llm import SemanticCache
from redisvl.utils.vectorize import HFTextVectorizer

cache = SemanticCache(
    name="llmcache",
    vectorizer=HFTextVectorizer(model="redis/langcache-embed-v2"),
)
```

`redis/langcache-embed-v2` is trained for matching cache prompts. Any vectorizer works, including hosted providers that need no local model.

Leaving the argument out is deprecated. The extension still falls back to a local Hugging Face model, which needs the `sentence-transformers` extra and downloads the model on first use: `redis/langcache-embed-v1` for `SemanticCache`, and `sentence-transformers/all-mpnet-base-v2` for the other two. It also emits a `DeprecationWarning` naming the model. A future major release will require the argument.

Stored data only matches queries embedded with the model that wrote it. If you relied on the fallback, pass that same model explicitly to keep using what you have stored. Two models with the same output size, such as `langcache-embed-v1` and `-v2`, fit the same index without an error, so a mismatch shows up only as wrong matches. To move a cache to a different model of the same output size, call `clear()` and let it refill; if the size differs, call `delete()` and construct the cache again with the new vectorizer. `overwrite=True` rebuilds the index but keeps the stored entries and their old vectors. Distances also differ between models, so check your distance threshold after switching.

This migration assumes RedisVL manages the index. With `create_index=False`, `delete()` raises, and `SemanticCache.clear()` deletes every key under the cache name's prefix: if that name is an alias onto an index with a different prefix, clearing leaves the old vectors in the index and can remove unrelated keys. Coordinate a model change with whoever provisions the index instead; [What an attach-only instance may still do](../user_guide/installation.md#what-an-attach-only-instance-may-still-do) explains how each `clear()` chooses its keys.

## Instance names and key prefixes

Each extension instance keeps its data under its name. Its keys are `<name>:<id>`, and the search index it creates covers the prefix `<name>:`, so an instance named `support` never reads, expires or deletes the data of one named `support_v2`. A `MessageHistory` or `SemanticMessageHistory` given an explicit `prefix` uses `<prefix>:` in the same way.

The separator is what keeps two names apart, so a name that contains it can still nest under another. The index of an instance named `support` covers the keys of one named `support:billing`, and clearing or deleting the first removes the data of the second. Give instances that share a database names in which neither is the other followed by `:`.

Route names follow the same rule inside one router. A route's references are stored as `<router>:<route>:<hash>`, and `get_route_references(route_name=...)` and `delete_route_references(route_name=...)` select exactly the named route, so a route named `billing` and one named `billing:refunds` are kept apart.

### Indexes created by earlier releases

Up to RedisVL 0.35.0, the extensions created their indexes over the bare name (`support` rather than `support:`). Such an index also covers the keys of every instance whose name starts with the same characters, so with instances named `cache_1` and `cache_10`, `SemanticCache` hits, message history reads and router matches of the first could include the second's entries, and `clear()` or `delete()` on the first could remove them. The keys themselves have not changed.

No migration is required. An existing index keeps working as it did, and if no other keys start with its bare prefix (another instance's name, or a history's explicit `prefix`), its wider coverage reaches nothing and there is nothing to gain from rebuilding it. When RedisVL manages the index (the default, `create_index=True`), the extension logs a warning only when it finds another index whose name starts with the bare prefix, and the warning names those indexes. It compares index names only, so it cannot see a history whose explicit `prefix` overlaps, or other application keys that start with the same characters, and with `create_index=False` it does not read the live index at all.

To scope an index to its own keys, rebuild it. Rebuilding changes only the index definition, so no data is lost: drop the index while keeping its documents, then construct the extension again, and Redis indexes the existing keys under the new prefix in the background.

```python
from redisvl.index import SearchIndex

SearchIndex.from_existing("support", redis_url="redis://localhost:6379").delete(drop=False)
# Constructing the extension again creates the index over "support:".
```

`SemanticCache`, `SemanticMessageHistory` and `SemanticRouter` do the same when constructed with `overwrite=True`, which rebuilds the index without deleting documents. For `SemanticRouter`, `overwrite=True` also writes the references of the routes you pass, so construct it with its full set of routes. Dropping and creating an index needs a credential allowed to run `FT.DROPINDEX` and `FT.CREATE`. Search results are incomplete until the background indexing finishes, which for a router can mean missed or wrong routes, so rebuild a router or a semantic message history when it is quiet.

Rebuilt indexes only work forwards. Earlier releases reject an index over `<name>:` as a schema mismatch (`SemanticCache`, `SemanticMessageHistory` and `SemanticRouter` raise `ValueError`; `MessageHistory` attaches), so upgrade every process that shares a Redis database before any of them creates or rebuilds an index. To go back to an earlier release after that, construct with `overwrite=True` on that release, which rebuilds the index over the bare name without deleting documents.

An index you provision yourself for `create_index=False` should use the prefix `<name>:` as well. A credential whose key patterns are `~<name>:*` can query an index over `<name>:` but, as measured on Redis 8.4, is refused on an index over the bare `<name>`; see [Key permissions](../user_guide/installation.md#key-permissions).

## Semantic Cache

LLM API calls are expensive and slow. If users ask similar questions, you're paying to generate similar answers repeatedly. Semantic caching solves this by storing responses and returning cached answers when similar prompts are seen again.

### How It Works

When a prompt arrives, the cache embeds it and searches for similar cached prompts. If a match is found within the configured distance threshold, the cached response is returned immediately—no LLM call needed. If no match is found, you call the LLM, store the prompt-response pair, and return the response.

The key insight is "similar" rather than "identical." Traditional caching requires exact matches. Semantic caching matches by meaning, so "What's the capital of France?" and "Tell me France's capital city" can hit the same cache entry.

### Threshold Tuning

The distance threshold controls how similar prompts must be to match. A strict threshold (low value, like 0.05) requires near-identical prompts. A loose threshold (higher value, like 0.3) matches more liberally.

Too strict, and you miss valid cache hits. Too loose, and you return wrong answers for different questions. Start strict, monitor cache quality in production, and loosen gradually based on observed behavior.

### Multi-Tenant Isolation

In applications serving multiple users or contexts, you often want separate cache spaces. Filters let you scope cache lookups—for example, caching per-user or per-conversation so one user's cached answers don't leak to another.

### Redis vs LangCache managed service

```{warning}
`LangCacheSemanticCache` is deprecated because the Redis LangCache service is approaching end of life, and it will be removed in a future release. For a managed replacement, use [Redis Iris Playbooks](https://redis.io/agent-playbooks/) through the [`redis-iris`](https://pypi.org/project/redis-iris/) SDK. To run the cache yourself, use `SemanticCache` with a Redis 8 database.
```

`SemanticCache` stores data in your Redis deployment and uses RedisVL’s search index under the hood—you control sizing, networking, and advanced filtering with {doc}`FilterExpression </api/filter>`.

`LangCacheSemanticCache` is the deprecated hosted alternative. It uses the LangCache API endpoint instead of Redis directly. While these are similar, they do not share all the same properties. Refer to {doc}`/user_guide/03_llmcache` to see `SemanticCache` in detail, and {doc}`/user_guide/13_langcache_semantic_cache` covers `LangCacheSemanticCache` in detail.

## Embeddings Cache

Embedding APIs have per-token costs, and computing the same embedding repeatedly wastes money. The embeddings cache stores computed embeddings and returns them on subsequent requests for the same content.

### How It Works

Unlike semantic cache (which uses similarity search), embeddings cache uses exact key matching. A deterministic hash is computed from the input text and model name. If that hash exists in the cache, the stored embedding is returned. If not, the embedding is computed, stored, and returned.

This is useful when the same content is embedded multiple times—common in applications where users submit similar queries, or where documents are re-processed periodically.

### Wrapping Vectorizers

The embeddings cache can wrap any {doc}`vectorizer </concepts/utilities>`, adding transparent caching. Calling the wrapped vectorizer checks the cache first. This requires no changes to your embedding code—just wrap the vectorizer and caching happens automatically.

## Message History

LLMs are stateless. To have a conversation, you must include previous messages in each prompt. Message history manages this context, storing conversation turns and retrieving them when building prompts.

```{note}
`SessionManager` and `SemanticSessionManager` have been renamed to `MessageHistory` and `SemanticMessageHistory`. The old names are deprecated and will be removed in a future release.
```

### Storage Model

Each message includes a role (user, assistant, system, or tool), the message content, a timestamp, and a session identifier. The session tag groups messages into conversations—you might have one session per user, per chat thread, or per agent instance.

### Retrieval Strategies

The simplest retrieval is by recency: get the N most recent messages. This works for short conversations but breaks down when context exceeds the LLM's token limit or when relevant information appeared earlier in a long conversation.

Semantic message history adds vector search. Messages are embedded, and you can retrieve by relevance rather than recency. This is powerful for long conversations where the user might reference something said much earlier, or for agents that need to recall specific instructions from their setup.

### Session Isolation

Session tags are critical for multi-user applications. Each user's conversation should be isolated, so retrieving context for User A doesn't include messages from User B. The session tag provides this isolation, and you can structure sessions however makes sense—per-user, per-thread, per-agent, or any other grouping.

**Learn more:** {doc}`/user_guide/07_message_history` explains conversation management in detail.

## Semantic Router

Semantic routing classifies queries into predefined categories based on meaning. It's a lightweight alternative to classification models, useful for intent detection, topic routing, and guardrails.

### How It Works

You define routes, each with a name and a set of reference phrases that represent that category. The router embeds all references and indexes them. At runtime, an incoming query is embedded and compared against all route references. The route whose references are closest to the query wins—if it's within the configured distance threshold.

For example, a customer support router might have routes for "billing," "technical support," and "account management," each with 5-10 reference phrases. When a user asks "I can't log into my account," the router matches it to the "account management" route based on semantic similarity to that route's references.

### Threshold and Aggregation

Each route has its own distance threshold, controlling how close queries must be to match. Routes can also specify how to aggregate distances when multiple references match—taking the average or minimum distance.

If no route matches (all distances exceed their thresholds), the router returns no match. This lets you handle out-of-scope queries gracefully rather than forcing a classification.

### Use Cases

Semantic routing is useful for intent classification (determining what a user wants), topic detection (categorizing content), guardrails (detecting and blocking certain query types), and agent dispatch (sending queries to specialized sub-agents).

**Learn more:** {doc}`/user_guide/08_semantic_router` walks through routing setup in detail.

---

**Related concepts:** {doc}`queries` explains the query types used internally by extensions. {doc}`utilities` covers vectorizers used for embedding.
