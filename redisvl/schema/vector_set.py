"""Schema for Redis vector sets.

A vector set is a single Redis key holding elements, each with a vector and an
optional JSON object of attributes. Its storage settings (quantisation,
dimensionality reduction, graph degree) are fixed by the first ``VADD``.
:class:`VectorSetSchema` declares them once, so every write sends the same
options and a mismatch with an existing set fails on the first batch with the
server's own error.
"""

from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class VectorSetQuantization(str, Enum):
    """How a vector set stores its vectors.

    ``Q8`` (signed 8-bit, the server default) is about 4x smaller than full
    precision, ``BIN`` (binary) about 32x smaller with lower recall, and
    ``NOQUANT`` keeps 32-bit floats.
    """

    Q8 = "q8"
    BIN = "bin"
    NOQUANT = "noquant"

    @classmethod
    def _missing_(cls, value: object) -> "VectorSetQuantization | None":
        if isinstance(value, str):
            lowered = value.lower()
            for member in cls:
                if member.value == lowered:
                    return member
        return None


# VINFO reports quantisation under its own names.
_VINFO_QUANT_TYPES = {
    "int8": VectorSetQuantization.Q8,
    "bin": VectorSetQuantization.BIN,
    "f32": VectorSetQuantization.NOQUANT,
}


class VectorSetSchema(BaseModel):
    """Declares a vector set: its key and the options of every ``VADD``.

    .. code-block:: python

        from redisvl.schema import VectorSetSchema

        schema = VectorSetSchema(name="products", dims=768, quantization="q8")

    Attributes:
        name: The Redis key holding the vector set.
        dims: The dimensionality of the vectors you write. With ``reduce``,
            this is the input dimensionality and ``reduce`` the stored one.
        quantization: ``q8`` (default), ``bin`` or ``noquant``.
        reduce: Random-projection target dimensionality, smaller than ``dims``.
        m: Maximum HNSW links per node (server default 16).
        ef_construction: Build-time exploration factor, sent as ``VADD ... EF``
            (server default 200).
        cas: Collect neighbour candidates in a background thread (``VADD ...
            CAS``).
    """

    model_config = ConfigDict(extra="forbid", use_enum_values=False)

    name: str = Field(min_length=1)
    dims: int = Field(gt=0)
    quantization: VectorSetQuantization = VectorSetQuantization.Q8
    reduce: int | None = Field(default=None, gt=0)
    m: int | None = Field(default=None, gt=0)
    ef_construction: int | None = Field(default=None, gt=0)
    cas: bool = False

    @model_validator(mode="after")
    def _reduce_below_dims(self) -> "VectorSetSchema":
        if self.reduce is not None and self.reduce >= self.dims:
            raise ValueError(
                f"reduce ({self.reduce}) must be smaller than dims ({self.dims})"
            )
        return self

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VectorSetSchema":
        """Build a schema from a dictionary."""
        return cls.model_validate(data)

    @classmethod
    def from_yaml(cls, file_path: str) -> "VectorSetSchema":
        """Build a schema from a YAML file.

        .. code-block:: yaml

            name: products
            dims: 768
            quantization: q8
        """
        path = Path(file_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Schema file {file_path} does not exist")
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Schema file {file_path} does not hold a mapping")
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the schema to a dictionary, omitting unset options."""
        data = self.model_dump(exclude_none=True)
        data["quantization"] = self.quantization.value
        return data

    def to_yaml(self, file_path: str, overwrite: bool = True) -> None:
        """Write the schema to a YAML file."""
        path = Path(file_path).resolve()
        if path.exists() and not overwrite:
            raise FileExistsError(f"Schema file {file_path} already exists.")
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def _from_vinfo(cls, name: str, info: dict[str, Any]) -> "VectorSetSchema":
        """Recover a schema from a decoded ``VINFO`` reply."""
        quant = _VINFO_QUANT_TYPES.get(str(info.get("quant-type")))
        if quant is None:
            raise ValueError(
                f"Unrecognised quantisation type {info.get('quant-type')!r} "
                f"in VINFO for {name!r}"
            )
        vector_dim = int(info["vector-dim"])
        input_dim = int(info.get("projection-input-dim") or 0)
        return cls(
            name=name,
            dims=input_dim or vector_dim,
            reduce=vector_dim if input_dim else None,
            quantization=quant,
            m=int(info["hnsw-m"]) if info.get("hnsw-m") is not None else None,
        )

    def vadd_options(self) -> tuple[list[Any], list[Any]]:
        """The ``VADD`` arguments placed before and after the vector.

        ``REDUCE`` must come immediately before the vector; quantisation and
        graph options follow the element name.
        """
        before: list[Any] = []
        if self.reduce is not None:
            before += ["REDUCE", self.reduce]
        after: list[Any] = []
        if self.cas:
            after.append("CAS")
        after.append(self.quantization.value.upper())
        if self.ef_construction is not None:
            after += ["EF", self.ef_construction]
        if self.m is not None:
            after += ["M", self.m]
        return before, after
