import asyncio
import importlib
import inspect
import json
import numbers
import sys
import warnings
from contextlib import contextmanager
from enum import Enum
from functools import wraps
from time import time
from typing import Any, Callable, Coroutine, Generic, ParamSpec, Sequence, TypeVar, cast
from warnings import warn

from pydantic import BaseModel
from ulid import ULID

from redisvl.types import SyncRedisClient

T = TypeVar("T")
R = TypeVar("R")
P = ParamSpec("P")
C = TypeVar("C", bound=type)


def create_ulid() -> str:
    """Generate a unique identifier to group related Redis documents."""
    return str(ULID())


def current_timestamp() -> float:
    """Generate a unix epoch timestamp to assign to Redis documents."""
    return time()


def model_to_dict(model: BaseModel) -> dict[str, Any]:
    """
    Custom serialization function that converts a Pydantic model to a dict,
    serializing Enum fields to their values, and handling nested models and lists.
    """

    def serialize_item(item):
        if isinstance(item, Enum):
            return item.value.lower()
        elif isinstance(item, BaseModel):
            # Recursively serialize nested BaseModel instances with exclude_defaults=False
            nested_data = item.model_dump(exclude_none=True, exclude_defaults=False)
            return {key: serialize_item(value) for key, value in nested_data.items()}
        elif isinstance(item, dict):
            return {key: serialize_item(value) for key, value in item.items()}
        elif isinstance(item, list):
            return [serialize_item(element) for element in item]
        else:
            return item

    # Use exclude_defaults=False to preserve all field attributes including new ones
    serialized_data = model.model_dump(exclude_none=True, exclude_defaults=False)
    for key, value in serialized_data.items():
        serialized_data[key] = serialize_item(value)
    return serialized_data


def validate_vector_dims(v1: int, v2: int) -> None:
    """Check the equality of vector dimensions."""
    if v1 != v2:
        raise ValueError(
            "Invalid vector dimensions! " f"Vector has dims defined as {v1}",
            f"Vector field has dims defined as {v2}",
            "Vector dims must be equal in order to perform similarity search.",
        )


def serialize(data: Any) -> str:
    """Serlize the input into a string."""
    return json.dumps(data)


def deserialize(data: str) -> Any:
    """Deserialize the input from a string."""
    return json.loads(data)


def deprecated_argument(
    argument: str, replacement: str | None = None
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    Decorator to warn if a deprecated argument is passed.

    When the wrapped function is called, the decorator will warn if the
    deprecated argument is passed as an argument or keyword argument.

    NOTE: The @deprecated_argument decorator should not fall "outside"
    of the @classmethod decorator, but instead should come between
    it and the method definition. For example:

        class MyClass:
            @classmethod
            @deprecated_argument("old_arg", "new_arg")
            @other_decorator
            def test_method(cls, old_arg=None, new_arg=None):
                pass
    """
    message = (
        f"Argument {argument} is deprecated and will be removed in a future release."
    )
    if replacement:
        message += f" Use {replacement} instead."

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        # The documented usage puts this decorator inside
        # @classmethod/@staticmethod, so this branch only covers the reversed
        # order; a classmethod object is not a Callable to the type system,
        # hence the casts.
        if isinstance(func, (classmethod, staticmethod)):
            underlying = cast(Callable[P, R], func.__func__)

            @wraps(underlying)
            def inner_wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
                if argument in kwargs:
                    warn(message, DeprecationWarning, stacklevel=2)
                else:
                    sig = inspect.signature(underlying)
                    bound_args = sig.bind(*args, **kwargs)
                    if argument in bound_args.arguments:
                        warn(message, DeprecationWarning, stacklevel=2)
                return underlying(*args, **kwargs)

            if isinstance(func, classmethod):
                return cast(Callable[P, R], classmethod(inner_wrapped))
            else:
                return cast(Callable[P, R], staticmethod(inner_wrapped))
        else:

            @wraps(func)
            def inner_normal(*args: P.args, **kwargs: P.kwargs) -> R:
                if argument in kwargs:
                    warn(message, DeprecationWarning, stacklevel=2)
                else:
                    sig = inspect.signature(func)
                    bound_args = sig.bind(*args, **kwargs)
                    if argument in bound_args.arguments:
                        warn(message, DeprecationWarning, stacklevel=2)
                return func(*args, **kwargs)

            return inner_normal

    return decorator


@contextmanager
def assert_no_warnings():
    """
    Assert that a function does not emit any warnings when called.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def deprecated_function(
    name: str | None = None, replacement: str | None = None
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    Decorator to mark a function as deprecated.

    When the wrapped function is called, the decorator will log a deprecation
    warning.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        fn_name = name or func.__name__
        warning_message = (
            f"Function {fn_name} is deprecated and will be "
            "removed in a future release. "
        )
        if replacement:
            warning_message += replacement

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            warn(warning_message, category=DeprecationWarning, stacklevel=3)
            return func(*args, **kwargs)

        return wrapper

    return decorator


def deprecated_class(
    name: str | None = None, replacement: str | None = None
) -> Callable[[C], C]:
    """
    Decorator to mark a class as deprecated.

    When the decorated class is instantiated, the decorator will emit a
    deprecation warning.

    Args:
        name: Optional custom name for the class in the warning message.
              If not provided, uses the class's __name__.
        replacement: Optional message describing what to use instead.

    Example:
        @deprecated_class(replacement="Use NewClass instead.")
        class OldClass:
            pass
    """

    def decorator(cls: C) -> C:
        class_name = name or cls.__name__
        warning_message = (
            f"Class {class_name} is deprecated and will be "
            "removed in a future release. "
        )
        if replacement:
            warning_message += replacement

        # getattr/setattr rather than attribute access: `cls` is typed as a
        # class object, so mypy resolves `cls.__init__` to the metaclass slot.
        original_init = getattr(cls, "__init__")

        @wraps(original_init)
        def new_init(self: Any, *args: Any, **kwargs: Any) -> None:
            # Emit only once per instance. When a deprecated subclass wraps a
            # deprecated parent, both __init__ wrappers run via super().__init__;
            # the sentinel keeps that to a single warning.
            if not getattr(self, "_deprecation_warned", False):
                warn(warning_message, category=DeprecationWarning, stacklevel=2)
                try:
                    object.__setattr__(self, "_deprecation_warned", True)
                except Exception:
                    pass
            original_init(self, *args, **kwargs)

        setattr(cls, "__init__", new_init)
        return cls

    return decorator


def sync_wrapper(fn: Callable[[], Coroutine[Any, Any, Any]]) -> Callable[[], None]:
    def wrapper():
        # Check if the interpreter is shutting down
        if sys is None or getattr(sys, "_getframe", None) is None:
            # Interpreter is shutting down, skip cleanup
            return

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        except Exception:
            # Any other exception during loop detection means we should skip cleanup
            return

        try:
            if loop is None or not loop.is_running():
                # Check if asyncio module is still available
                if asyncio is None:
                    return

                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            task = loop.create_task(fn())
            loop.run_until_complete(task)
        except (RuntimeError, AttributeError, TypeError):
            # This could happen if an object stored an event loop and now
            # that event loop is closed, or if asyncio modules are being
            # torn down during interpreter shutdown.
            #
            # Silently ignore - attempting to log during shutdown can cause
            # errors when logging handlers are being torn down.
            return
        except Exception:
            # Any other unexpected exception should be silently ignored during shutdown
            return

    return wrapper


class LoopLocal(Generic[T]):
    """An asyncio primitive that is rebuilt whenever the running loop changes.

    ``asyncio.Lock``, ``Event``, ``Semaphore`` and ``Condition`` record the
    loop that first makes them wait and raise ``RuntimeError`` if awaited from
    any other. An object that holds one for its whole lifetime therefore
    breaks as soon as it is used on a second loop -- a later ``asyncio.run``
    in a worker that starts one per job, or a fresh pytest-asyncio loop per
    test. A primitive that only has to coordinate tasks within one loop can
    be discarded when the loop changes, so :meth:`get` builds a fresh one
    from ``factory`` whenever it is called from a loop other than the one the
    current primitive was built on.

    Only a call that actually waits performs the loop check: an uncontended
    ``Lock.acquire()`` or an ``Event.wait()`` on a set event returns without
    it, so tests need callers that really wait.
    """

    __slots__ = ("_factory", "_value", "_loop")

    def __init__(self, factory: Callable[[], T]) -> None:
        self._factory = factory
        self._value: T | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def get(self) -> T:
        """Return the primitive for the running loop, building it if needed."""
        loop = asyncio.get_running_loop()
        if self._value is None or self._loop is not loop:
            self._value = self._factory()
            self._loop = loop
        return self._value


def norm_cosine_distance(value: float) -> float:
    """
    Normalize a cosine distance to a similarity score between 0 and 1.
    """
    return min(max((2 - value) / 2, 0), 1)


def denorm_cosine_distance(value: float) -> float:
    """
    Denormalize a similarity score between 0 and 1 to a cosine distance between
    0 and 2.
    """
    return max(2 - 2 * value, 0)


MAX_COSINE_DISTANCE = 2.0
"""The largest COSINE distance, between two exactly opposite vectors."""


def validate_distance_threshold(
    distance_threshold: float, *, max_distance: float | None
) -> float:
    """Validate a vector distance threshold and return it as a float.

    A real number from 0 to ``max_distance`` inclusive, or with no upper bound
    when ``max_distance`` is None, for a metric such as L2 whose distances are
    unbounded. A bool is refused even though it is an ``int``. NaN fails the
    range check; accepted, it would make every lookup miss without an error,
    because every comparison with NaN is false.

    Raises:
        TypeError: If the threshold is not a real number, or is a bool.
        ValueError: If the threshold is negative, above ``max_distance``, or
            NaN.
    """
    if isinstance(distance_threshold, bool) or not isinstance(
        distance_threshold, numbers.Real
    ):
        raise TypeError(
            "distance_threshold must be a real number, got "
            f"{type(distance_threshold).__name__}"
        )
    if max_distance is None:
        if not distance_threshold >= 0:
            raise ValueError(
                f"distance_threshold must be non-negative, got {distance_threshold}"
            )
    elif not 0 <= distance_threshold <= max_distance:
        raise ValueError(
            f"Distance must be between 0 and {max_distance:g}, got {distance_threshold}"
        )
    return float(distance_threshold)


def norm_l2_distance(value: float) -> float:
    """
    Normalize the L2 distance.
    """
    return 1 / (1 + value)


def denorm_l2_distance(value: float) -> float:
    """
    Denormalize a similarity score between 0 and 1 to an L2 distance.

    Returns ``sys.float_info.max`` for a score of 0 (or any score small enough
    for ``1 / value`` to overflow), matching the largest finite float radius
    accepted by Redis vector range queries.
    """
    if value <= 1 / sys.float_info.max:
        return sys.float_info.max
    return max(1 / value - 1, 0.0)


# Redis glob specials (https://redis.io/docs/latest/commands/keys/). ``]``, ``^``
# and ``-`` are absent deliberately: they only bite inside a ``[...]`` class,
# which can never open once ``[`` is escaped.
_GLOB_METACHARACTERS = frozenset("\\*?[")


def match_pattern(*segments: str) -> str:
    """Build a ``SCAN``/``KEYS`` ``MATCH`` pattern from literal key segments.

    Every segment -- prefix, separator, cache or route name -- is escaped, so a
    name containing glob metacharacters matches its own keys instead of someone
    else's. Build patterns here rather than interpolating names into a pattern.

    Args:
        *segments (str): Literal parts of the key prefix, in order. Passing none
            (or only empty ones) yields ``"*"``.

    Returns:
        str: A pattern matching exactly the keys starting with those segments.
    """
    return (
        "".join(
            "\\" + char if char in _GLOB_METACHARACTERS else char
            for segment in segments
            for char in segment
        )
        + "*"
    )


def scan_by_pattern(
    redis_client: SyncRedisClient,
    pattern: str,
) -> Sequence[str]:
    """
    Scan the Redis database for keys matching a specific pattern.

    Uses scan_iter, so this is correct for both standalone and cluster clients:
    on a cluster, SCAN is broadcast to every primary and each one has to be
    iterated on its own node-local cursor.

    Args:
        redis_client (SyncRedisClient): The Redis client instance. Standalone
            or cluster.
        pattern (str): The pattern to match keys against.

    Returns:
        List[str]: A dictionary containing the keys and their values.
    """
    from redisvl.redis.utils import convert_bytes

    return convert_bytes(list(redis_client.scan_iter(match=pattern)))


def lazy_import(module_path: str) -> Any:
    """
    Lazily import a module or object from a module only when it's actually used.

    This function helps reduce startup time and avoid unnecessary dependencies
    by only importing modules when they are actually needed.

    Args:
        module_path (str): The import path, e.g., "numpy" or "numpy.array"

    Returns:
        Any: The imported module or object, or a proxy that will import it when used

    Examples:
        >>> np = lazy_import("numpy")
        >>> # numpy is not imported yet
        >>> array = np.array([1, 2, 3])  # numpy is imported here

        >>> array_func = lazy_import("numpy.array")
        >>> # numpy is not imported yet
        >>> arr = array_func([1, 2, 3])  # numpy is imported here
    """
    parts = module_path.split(".")
    top_module_name = parts[0]

    # Check if the module is already imported and we're not trying to access a specific attribute
    if top_module_name in sys.modules and len(parts) == 1:
        return sys.modules[top_module_name]

    # Create a proxy class that will import the module when any attribute is accessed
    class LazyModule:
        def __init__(self, module_path: str):
            self._module_path = module_path
            self._module = None
            self._parts = module_path.split(".")

        def _import_module(self):
            """Import the module or attribute on first use"""
            if self._module is not None:
                return self._module

            try:
                # Import the base module
                base_module_name = self._parts[0]
                module = importlib.import_module(base_module_name)

                # If we're importing just the module, return it
                if len(self._parts) == 1:
                    self._module = module
                    return module

                # Otherwise, try to get the specified attribute or submodule
                obj = module
                for part in self._parts[1:]:
                    try:
                        obj = getattr(obj, part)
                    except AttributeError:
                        # Attribute doesn't exist - we'll raise this error when the attribute is accessed
                        return None

                self._module = obj
                return obj
            except ImportError as e:
                # Store the error to raise it when the module is accessed
                self._import_error = e
                return None

        def __getattr__(self, name: str) -> Any:
            # Import the module if it hasn't been imported yet
            if self._module is None:
                module = self._import_module()

                # If import failed, raise the appropriate error
                if module is None:
                    # Use direct dictionary access to avoid recursion
                    if "_import_error" in self.__dict__:
                        raise ImportError(
                            f"Failed to lazily import {self._module_path}: {self._import_error}"
                        )
                    else:
                        # This means we couldn't find the attribute in the module path
                        raise AttributeError(
                            f"module '{self._parts[0]}' has no attribute '{self._parts[1]}'"
                        )

            # If we have a module, get the requested attribute
            if hasattr(self._module, name):
                return getattr(self._module, name)

            # If the attribute doesn't exist, raise AttributeError
            raise AttributeError(
                f"module '{self._module_path}' has no attribute '{name}'"
            )

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            # Import the module if it hasn't been imported yet
            if self._module is None:
                module = self._import_module()

                # If import failed, raise the appropriate error
                if module is None:
                    # Use direct dictionary access to avoid recursion
                    if "_import_error" in self.__dict__:
                        raise ImportError(
                            f"Failed to lazily import {self._module_path}: {self._import_error}"
                        )
                    else:
                        # This means we couldn't find the attribute in the module path
                        raise ImportError(
                            f"Failed to find {self._module_path}: module '{self._parts[0]}' has no attribute '{self._parts[1]}'"
                        )

            # If the imported object is callable, call it
            if callable(self._module):
                return self._module(*args, **kwargs)

            # If it's not callable, this is an error
            raise TypeError(f"{self._module_path} is not callable")

    return LazyModule(module_path)
