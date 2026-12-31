import math

from redisvl.query.filter import FilterExpression, intersect_with_filter
from redisvl.utils.stopwords import get_stopwords
from redisvl.utils.token_escaper import TokenEscaper


def _parse_text_weights(weights: dict[str, float] | None) -> dict[str, float]:
    parsed_weights: dict[str, float] = {}
    if not weights:
        return parsed_weights
    for word, weight in weights.items():
        word = word.strip().lower()
        if not word or " " in word:
            raise ValueError(
                f"Only individual words may be weighted. Got {{ {word}:{weight} }}"
            )
        # A bool is an int, and NaN fails every comparison, so neither is
        # caught by a plain ``weight < 0`` check: both would render into the
        # query as ``$weight:True`` / ``$weight:nan``, as would ``inf``.
        # The chained comparison rejects NaN and both infinities while still
        # admitting a huge int, which a comparison handles without overflow.
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not 0 <= weight < math.inf
        ):
            raise ValueError(
                "Weights must be a finite, non-negative number. "
                f"Got {{ {word}:{weight} }}"
            )
        parsed_weights[word] = weight
    return parsed_weights


class FullTextQueryHelper:
    """Convert raw user queries into Redis full-text queries - tokenizes, escapes, and filters stopwords from the query."""

    def __init__(
        self,
        stopwords: str | set[str] | None = "english",
        text_weights: dict[str, float] | None = None,
    ):
        self._stopwords = self._get_stopwords(stopwords)
        self._text_weights = _parse_text_weights(text_weights)

    @property
    def stopwords(self) -> set[str]:
        """Return the stopwords used in the query.
        Returns:
            Set[str]: The stopwords used in the query.
        """
        return self._stopwords.copy() if self._stopwords else set()

    @property
    def text_weights(self) -> dict[str, float]:
        """Get the text weights.

        Returns:
            Dictionary of word:weight mappings.
        """
        return self._text_weights

    def build_query_string(
        self,
        text: str,
        text_field_name: str,
        filter_expression: str | FilterExpression | None = None,
    ) -> str:
        """Build the full-text query string for text search with optional filtering."""
        # The text clause is optional (~) so that it contributes to scoring
        # without excluding documents; the filter stays required.
        text_clause = f"~@{text_field_name}:({self._tokenize_and_escape_query(text)})"

        return f"({intersect_with_filter(text_clause, filter_expression)})"

    def _get_stopwords(self, stopwords: str | set[str] | None = "english") -> set[str]:
        """Get the stopwords to use in the query.

        Args:
            stopwords (Optional[Union[str, Set[str]]]): The stopwords to use. If a string
                such as "english" "german" is provided then a default set of stopwords for that
                language will be used. if a list, set, or tuple of strings is provided then those
                will be used as stopwords. Defaults to "english". if set to "None" then no stopwords
                will be removed.

        Returns:
            The set of stopwords to use.

        Raises:
            TypeError: If the stopwords are not a set, list, or tuple of strings.
        """
        if not stopwords:
            return set()
        elif isinstance(stopwords, str):
            return get_stopwords(stopwords)
        elif isinstance(stopwords, (set, list, tuple)) and all(
            isinstance(word, str) for word in stopwords
        ):
            return set(stopwords)
        else:
            raise TypeError("stopwords must be a set, list, or tuple of strings")

    def set_text_weights(self, weights: dict[str, float]):
        """Set or update the text weights for the query.

        Args:
            weights: Dictionary of word:weight mappings
        """
        self._text_weights = _parse_text_weights(weights)

    def _tokenize_and_escape_query(self, user_query: str) -> str:
        """Convert a raw user query to a redis full text query joined by ORs

        Args:
            user_query (str): The user query to tokenize and escape.

        Returns:
            str: The tokenized and escaped query string.

        Raises:
            ValueError: If the text string becomes empty after stopwords are removed.
        """
        escaper = TokenEscaper()

        token_list = []
        for token in user_query.split():
            word = token.strip().strip(",").replace("“", "").replace("”", "").lower()
            if not word or word in self._stopwords:
                continue
            term = escaper.escape(word)
            if word in self._text_weights:
                term = f"{term}=>{{$weight:{self._text_weights[word]}}}"
            token_list.append(term)

        if not token_list:
            raise ValueError("text string cannot be empty after removing stopwords")
        return " | ".join(token_list)
