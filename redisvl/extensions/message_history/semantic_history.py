from typing import Any
from warnings import warn

from redis import Redis

from redisvl.extensions._namespace import matches_existing_schema
from redisvl.extensions.constants import (
    CONTENT_FIELD_NAME,
    CREATE_INDEX_OVERWRITE_CONFLICT,
    EXTERNAL_INDEX_DROP_CONFLICT,
    ID_FIELD_NAME,
    MESSAGE_VECTOR_FIELD_NAME,
    METADATA_FIELD_NAME,
    ROLE_FIELD_NAME,
    SESSION_FIELD_NAME,
    TIMESTAMP_FIELD_NAME,
    TOOL_FIELD_NAME,
    implicit_vectorizer_deprecation,
)
from redisvl.extensions.message_history import BaseMessageHistory
from redisvl.extensions.message_history.schema import (
    ChatMessage,
    SemanticMessageHistorySchema,
)
from redisvl.index import SearchIndex
from redisvl.query import CountQuery, FilterQuery, RangeQuery
from redisvl.query.filter import Tag
from redisvl.utils.log import get_logger
from redisvl.utils.utils import (
    MAX_COSINE_DISTANCE,
    deprecated_argument,
    serialize,
    validate_distance_threshold,
    validate_vector_dims,
)
from redisvl.utils.vectorize import BaseVectorizer, HFTextVectorizer

logger = get_logger(__name__)

# Used only when the caller passes no vectorizer, which is deprecated. It stays
# at the model existing data was written with until the fallback is removed.
DEFAULT_VECTORIZER_MODEL = "sentence-transformers/all-mpnet-base-v2"


class SemanticMessageHistory(BaseMessageHistory):

    @deprecated_argument("dtype", "vectorizer")
    def __init__(
        self,
        name: str,
        session_tag: str | None = None,
        prefix: str | None = None,
        vectorizer: BaseVectorizer | None = None,
        distance_threshold: float = 0.3,
        redis_client: Redis | None = None,
        redis_url: str = "redis://localhost:6379",
        connection_kwargs: dict[str, Any] | None = None,
        overwrite: bool = False,
        create_index: bool = True,
        **kwargs,
    ):
        """Initialize message history with index

        Semantic Message History stores the current and previous user text prompts
        and LLM responses to allow for enriching future prompts with session
        context. Message history is stored in individual user or LLM prompts and
        responses.

        Args:
            name (str): The name of the message history index.
            session_tag (Optional[str]): Tag to be added to entries to link to a specific
                conversation session. Defaults to instance ULID.
            prefix (Optional[str]): Prefix for the keys for this message data.
                Defaults to None and will be replaced with the index name.
            vectorizer (Optional[BaseVectorizer]): The vectorizer used to create embeddings.
                Pass one explicitly. Omitting it is deprecated: it falls back to
                ``HFTextVectorizer(model="sentence-transformers/all-mpnet-base-v2")``
                with a ``DeprecationWarning``, and a future major release will make it
                required. Data already stored under the fallback only matches queries
                embedded with that same model.
            distance_threshold (float): The maximum semantic distance to be
                included in the context, in Redis COSINE units [0-2]. The threshold is compared with the
                distance Redis reports, which on FLOAT16 and BFLOAT16 vectors can
                fall a little outside [0-2], so 0 and 2 are not exact at the edges.
                Defaults to 0.3.
            redis_client (Optional[Redis]): A Redis client instance. Defaults to
                None.
            redis_url (str, optional): The redis url. Defaults to redis://localhost:6379.
            connection_kwargs (Dict[str, Any]): The connection arguments
                for the redis client. Defaults to empty {}.
            overwrite (bool): Whether or not to force overwrite the schema for
                the semantic message index. Defaults to false.
            create_index (bool): Whether RedisVL creates and validates the index.
                When False the constructor issues no index command at all: the
                index must already exist with a compatible schema, including a
                COSINE vector field, since thresholds are COSINE distances, and a live
                index whose prefix or storage type differs is not detected --
                which produces empty results rather than an error. See
                :class:`~redisvl.extensions.cache.llm.SemanticCache` for a worked
                example, and :doc:`/user_guide/installation` for the ACL details.
                Defaults to True.

        Raises:
            TypeError: If the distance threshold is not a real number, or is a
                bool.
            ValueError: If the distance threshold is not between 0 and 2
                (Redis COSINE distance), or is NaN.
            ValueError: If both create_index is False and overwrite is True.

        The proposed schema will support a single vector embedding constructed
        from either the prompt or response in a single string.
        """
        connection_kwargs = connection_kwargs or {}
        if not create_index and overwrite:
            raise ValueError(CREATE_INDEX_OVERWRITE_CONFLICT)
        # Refuse a bad threshold before loading the default vectorizer.
        validate_distance_threshold(
            distance_threshold, max_distance=MAX_COSINE_DISTANCE
        )

        super().__init__(name, session_tag)

        prefix = prefix or name
        dtype = kwargs.pop("dtype", None)

        # Validate a provided vectorizer or set the default
        if vectorizer:
            if not isinstance(vectorizer, BaseVectorizer):
                raise TypeError("Must provide a valid redisvl.vectorizer class.")
            if dtype and vectorizer.dtype != dtype:
                raise ValueError(
                    f"Provided dtype {dtype} does not match vectorizer dtype {vectorizer.dtype}"
                )
        else:
            warn(
                implicit_vectorizer_deprecation(
                    "SemanticMessageHistory", DEFAULT_VECTORIZER_MODEL, dtype, kwargs
                ),
                DeprecationWarning,
                stacklevel=3,
            )
            vectorizer_kwargs = kwargs

            if dtype:
                vectorizer_kwargs.update(**{"dtype": dtype})

            vectorizer = HFTextVectorizer(
                model=DEFAULT_VECTORIZER_MODEL,
                **vectorizer_kwargs,
            )

        self._vectorizer = vectorizer

        self.set_distance_threshold(distance_threshold)

        schema = SemanticMessageHistorySchema.from_params(
            name, prefix, vectorizer.dims, vectorizer.dtype  # type: ignore
        )

        self._index = SearchIndex(
            schema=schema,
            redis_client=redis_client,
            redis_url=redis_url,
            connection_kwargs=connection_kwargs or None,
        )

        # Check for existing message history index
        self._create_index = create_index
        if create_index:
            if not overwrite and self._index.exists():
                existing_index = SearchIndex.from_existing(
                    name, redis_client=self._index._redis_client
                )
                if not matches_existing_schema(
                    existing_index.schema, self._index.schema
                ):
                    raise ValueError(
                        f"Existing index {name} schema does not match the user provided schema for the semantic message history. "
                        "If you wish to overwrite the index schema, set overwrite=True during initialization."
                    )
            self._index.create(overwrite=overwrite, drop=False)
        else:
            logger.debug(
                f"create_index=False: assuming index {name!r} exists over prefix "
                f"{schema.index.prefix!r} with {vectorizer.dims} vector dimensions. Its schema "
                "is not verified."
            )

        self._default_session_filter = Tag(SESSION_FIELD_NAME) == self._session_tag

    def __repr__(self) -> str:
        return (
            f"SemanticMessageHistory(name={self._name!r}, "
            f"session_tag={self._session_tag!r}, distance_threshold={self.distance_threshold})"
        )

    def clear(self) -> None:
        """Delete every message, leaving the index in place.

        Clears by index membership, so it removes the documents the live index
        covers. Available under ``create_index=False``; dropping the index is
        :meth:`delete`.

        Warning:
            Under ``create_index=False`` the live index is unverified, so if its
            prefix differs from this instance's it removes documents this
            instance never wrote. See :doc:`/user_guide/installation`.
        """
        self._index.clear()

    def delete(self) -> None:
        """Remove every message and drop the search index.

        Raises:
            ValueError: If ``create_index=False``. Use :meth:`clear` to
                remove the messages and leave the index standing.
        """
        if not self._create_index:
            raise ValueError(EXTERNAL_INDEX_DROP_CONFLICT)
        self._index.delete(drop=True)

    def drop(self, id: str | None = None) -> None:
        """Remove a specific exchange from the message history.

        Args:
            id (Optional[str]): The id of the message entry to delete.
                If None then the last entry is deleted.
        """
        if id is None:
            id = self.get_recent(top_k=1, raw=True)[0][ID_FIELD_NAME]  # type: ignore

        self._index._redis_client.delete(self._index.key(id))

    def count(self, session_tag=None):
        query = CountQuery(
            filter_expression=(
                Tag(SESSION_FIELD_NAME) == session_tag
                if session_tag
                else self._default_session_filter
            )
        )
        return self._index.query(query)

    @property
    def messages(self) -> list[str] | list[dict[str, str]]:
        """Returns every message in the current session, oldest first.

        The result is not bounded. For a bounded read of the latest messages,
        use ``get_recent(top_k=...)``.
        """
        # TODO raw or as_text?
        # TODO refactor method to use get_recent and support other session tags
        return_fields = [
            ID_FIELD_NAME,
            SESSION_FIELD_NAME,
            ROLE_FIELD_NAME,
            CONTENT_FIELD_NAME,
            TIMESTAMP_FIELD_NAME,
            TOOL_FIELD_NAME,
            METADATA_FIELD_NAME,
        ]

        query = FilterQuery(
            filter_expression=self._default_session_filter,
            return_fields=return_fields,
            num_results=self.count(),
        )
        query.sort_by(TIMESTAMP_FIELD_NAME, asc=True)
        messages = self._index.query(query)

        return self._format_context(messages, as_text=False)

    def get_relevant(
        self,
        prompt: str,
        as_text: bool = False,
        top_k: int = 5,
        fall_back: bool = False,
        session_tag: str | None = None,
        raw: bool = False,
        distance_threshold: float | None = None,
        role: str | list[str] | None = None,
    ) -> list[str] | list[dict[str, str]]:
        """Searches the message history for information semantically related to
        the specified prompt.

        This method uses vector similarity search with a text prompt as input.
        It checks for semantically similar prompts and responses and gets
        the top k most relevant previous prompts or responses to include as
        context to the next LLM call.

        Args:
            prompt (str): The message text to search for in message history
            as_text (bool): Whether to return the prompts and responses as text
            or as JSON.
            top_k (int): The number of previous messages to return. Default is 5.
            session_tag (Optional[str]): Tag of the entries linked to a specific
                conversation session. Defaults to instance ULID.
            distance_threshold (Optional[float]): The threshold for semantic
                vector distance, in Redis COSINE units [0-2]. Defaults to None,
                which uses the history's threshold.
            fall_back (bool): Whether to drop back to recent conversation history
                if no relevant context is found.
            raw (bool): Whether to return the full Redis hash entry or just the
                message.
            role (Optional[Union[str, List[str]]]): Filter messages by role(s).
                Can be a single role string ("system", "user", "llm", "tool") or
                a list of roles. If None, all roles are returned.

        Returns:
            Union[List[str], List[Dict[str,str]]: Either a list of strings, or a
            list of prompts and responses in JSON containing the most relevant.

        Raises:
            ValueError: If top_k is not an integer greater or equal to 0, or if
                role contains invalid values.
            TypeError: If `distance_threshold` is not a real number, or is a bool.
            ValueError: If `distance_threshold` is not between 0 and 2, or is NaN.
        """
        if type(top_k) != int or top_k < 0:
            raise ValueError("top_k must be an integer greater than or equal to -1")
        # override distance threshold. Note: 0 is a valid distance threshold
        # (exact match only), so only fall back on None.
        if distance_threshold is None:
            distance_threshold = self._distance_threshold
        else:
            distance_threshold = validate_distance_threshold(
                distance_threshold, max_distance=MAX_COSINE_DISTANCE
            )

        if top_k == 0:
            return []

        # Validate and normalize role parameter
        roles_to_filter = self._validate_roles(role)

        return_fields = [
            SESSION_FIELD_NAME,
            ROLE_FIELD_NAME,
            CONTENT_FIELD_NAME,
            TIMESTAMP_FIELD_NAME,
            TOOL_FIELD_NAME,
            METADATA_FIELD_NAME,
        ]

        session_filter = (
            Tag(SESSION_FIELD_NAME) == session_tag
            if session_tag
            else self._default_session_filter
        )

        # Combine session filter with role filter if provided
        filter_expression = session_filter
        if roles_to_filter is not None:
            if len(roles_to_filter) == 1:
                role_filter = Tag(ROLE_FIELD_NAME) == roles_to_filter[0]
            else:
                # Multiple roles - use OR logic
                role_filters = [Tag(ROLE_FIELD_NAME) == r for r in roles_to_filter]
                role_filter = role_filters[0]
                for rf in role_filters[1:]:
                    role_filter = role_filter | rf

            filter_expression = session_filter & role_filter

        query = RangeQuery(
            vector=self._vectorizer.embed(prompt),
            vector_field_name=MESSAGE_VECTOR_FIELD_NAME,
            return_fields=return_fields,
            distance_threshold=distance_threshold,
            num_results=top_k,
            return_score=True,
            filter_expression=filter_expression,
            dtype=self._vectorizer.dtype,
        )
        messages = self._index.query(query)

        # if we don't find semantic matches fallback to returning recent context
        if not messages and fall_back:
            return self.get_recent(
                as_text=as_text,
                top_k=top_k,
                raw=raw,
                session_tag=session_tag,
                role=role,
            )
        if raw:
            return messages
        return self._format_context(messages, as_text)

    def get_recent(
        self,
        top_k: int = 5,
        as_text: bool = False,
        raw: bool = False,
        session_tag: str | None = None,
        role: str | list[str] | None = None,
    ) -> list[str] | list[dict[str, str]]:
        """Retrieve the recent message history in sequential order.

        Args:
            top_k (int): The number of previous exchanges to return. Default is 5.
            as_text (bool): Whether to return the conversation as a single string,
                or list of alternating prompts and responses.
            raw (bool): Whether to return the full Redis hash entry or just the
                prompt and response
            session_tag (Optional[str]): Tag of the entries linked to a specific
                conversation session. Defaults to instance ULID.
            role (Optional[Union[str, List[str]]]): Filter messages by role(s).
                Can be a single role string ("system", "user", "llm", "tool") or
                a list of roles. If None, all roles are returned.

        Returns:
            Union[str, List[str]]: A single string transcription of the session
                or list of strings if as_text is false.

        Raises:
            ValueError: if top_k is not an integer greater than or equal to 0,
                or if role contains invalid values.
        """
        if type(top_k) != int or top_k < 0:
            raise ValueError("top_k must be an integer greater than or equal to 0")

        # Validate and normalize role parameter
        roles_to_filter = self._validate_roles(role)

        return_fields = [
            ID_FIELD_NAME,
            SESSION_FIELD_NAME,
            ROLE_FIELD_NAME,
            CONTENT_FIELD_NAME,
            TIMESTAMP_FIELD_NAME,
            TOOL_FIELD_NAME,
            METADATA_FIELD_NAME,
        ]

        session_filter = (
            Tag(SESSION_FIELD_NAME) == session_tag
            if session_tag
            else self._default_session_filter
        )

        # Combine session filter with role filter if provided
        filter_expression = session_filter
        if roles_to_filter is not None:
            if len(roles_to_filter) == 1:
                role_filter = Tag(ROLE_FIELD_NAME) == roles_to_filter[0]
            else:
                # Multiple roles - use OR logic
                role_filters = [Tag(ROLE_FIELD_NAME) == r for r in roles_to_filter]
                role_filter = role_filters[0]
                for rf in role_filters[1:]:
                    role_filter = role_filter | rf

            filter_expression = session_filter & role_filter

        query = FilterQuery(
            filter_expression=filter_expression,
            return_fields=return_fields,
            num_results=top_k,
        )
        query.sort_by(TIMESTAMP_FIELD_NAME, asc=False)
        messages = self._index.query(query)

        if raw:
            return messages[::-1]
        return self._format_context(messages[::-1], as_text)

    @property
    def distance_threshold(self):
        return self._distance_threshold

    def set_distance_threshold(self, threshold: float) -> None:
        """Set the history's semantic distance threshold.

        Args:
            threshold (float): The maximum semantic distance to be included in
                the context, in Redis COSINE units [0-2].

        Raises:
            TypeError: If the threshold is not a real number, or is a bool.
            ValueError: If the threshold is not between 0 and 2 (Redis COSINE
                distance), or is NaN.
        """
        self._distance_threshold = validate_distance_threshold(
            threshold, max_distance=MAX_COSINE_DISTANCE
        )

    def store(self, prompt: str, response: str, session_tag: str | None = None) -> None:
        """Insert a prompt:response pair into the message history. A timestamp
        is associated with each message so that they can be later sorted
        in sequential ordering after retrieval.

        Args:
            prompt (str): The user prompt to the LLM.
            response (str): The corresponding LLM response.
            session_tag (Optional[str]): Tag to be added to entries to link to a specific
                conversation session. Defaults to instance ULID.
        """
        self.add_messages(
            [
                {ROLE_FIELD_NAME: "user", CONTENT_FIELD_NAME: prompt},
                {ROLE_FIELD_NAME: "llm", CONTENT_FIELD_NAME: response},
            ],
            session_tag,
        )

    def add_messages(
        self, messages: list[dict[str, str]], session_tag: str | None = None
    ) -> None:
        """Insert a list of prompts and responses into the session memory.
        A timestamp is associated with each so that they can be later sorted
        in sequential ordering after retrieval.

        Args:
            messages (List[Dict[str, str]]): The list of user prompts and LLM responses.
            session_tag (Optional[str]): Tag to be added to entries to link to a specific
                conversation session. Defaults to instance ULID.
        """
        session_tag = session_tag or self._session_tag
        chat_messages: list[dict[str, Any]] = []

        for message in messages:
            content_vector = self._vectorizer.embed(message[CONTENT_FIELD_NAME])
            validate_vector_dims(
                len(content_vector),
                self._index.schema.fields[MESSAGE_VECTOR_FIELD_NAME].attrs.dims,  # type: ignore
            )

            chat_message = ChatMessage(
                role=message[ROLE_FIELD_NAME],
                content=message[CONTENT_FIELD_NAME],
                session_tag=session_tag,
                vector_field=content_vector,  # type: ignore
            )

            if TOOL_FIELD_NAME in message:
                chat_message.tool_call_id = message[TOOL_FIELD_NAME]
            if METADATA_FIELD_NAME in message:
                chat_message.metadata = serialize(message[METADATA_FIELD_NAME])

            chat_messages.append(chat_message.to_dict(dtype=self._vectorizer.dtype))

        self._index.load(data=chat_messages, id_field=ID_FIELD_NAME)

    def add_message(
        self, message: dict[str, str], session_tag: str | None = None
    ) -> None:
        """Insert a single prompt or response into the message history.
        A timestamp is associated with it so that it can be later sorted
        in sequential ordering after retrieval.

        Args:
            message (Dict[str,str]): The user prompt or LLM response.
            session_tag (Optional[str]): Tag to be added to entry to link to a specific
                conversation session. Defaults to instance ULID.
        """
        self.add_messages([message], session_tag)
