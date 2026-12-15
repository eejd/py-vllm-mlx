"""Opt-in, request-local readback of the sampler actually constructed.

A request opts in with the ``X-QuantBench-Sampler-Readback: 1`` header. The
server then allocates one :class:`SamplerReadbackCollector` for that request
and passes its sink to the engine as an internal keyword argument. The engine
reports either the values it built from resolved inputs, or a reason why its
path has no covered construction. Requests that did not opt in never allocate
a collector.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

SAMPLER_READBACK_HEADER = "X-QuantBench-Sampler-Readback"
SAMPLER_READBACK_KWARG = "sampler_readback_sink"
SCHEMA_VERSION = 1
SOURCE = "sampler-construction"
REASON_PATH_NOT_COVERED = "path-not-covered"
REASON_SPECULATIVE_PATH = "speculative-path-not-covered"
REASON_MULTIPLE_PROMPTS = "multiple-prompts"
REASON_NO_FINITE_VALUES = "no-finite-canonical-values"

SAMPLER_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
)
READBACK_FIELDS = (*SAMPLER_FIELDS, "max_tokens")


def is_requested(headers: Mapping[str, str] | None) -> bool:
    """Return True only for an explicit ``1`` opt-in header value."""
    if headers is None:
        return False
    return headers.get(SAMPLER_READBACK_HEADER, "").strip() == "1"


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


class SamplerReadbackSink:
    """Receives construction reports for exactly one request."""

    __slots__ = ("_reason", "_values")

    def __init__(self) -> None:
        self._values: dict[str, Any] | None = None
        self._reason: str | None = None

    def __call__(self, constructed: Mapping[str, Any]) -> None:
        # Only the allowlisted canonical fields are kept; anything else is ignored.
        values = {
            field: constructed[field]
            for field in READBACK_FIELDS
            if field in constructed and _finite_number(constructed[field])
        }
        if not values:
            self.decline(REASON_NO_FINITE_VALUES)
            return
        self._values = values
        self._reason = None

    def decline(self, reason: str) -> None:
        """Record that this request's path has no covered construction."""
        self._values = None
        self._reason = reason


class SamplerReadbackCollector:
    """Per-request holder of the sink and the readback payload derived from it."""

    __slots__ = ("sink",)

    def __init__(self) -> None:
        self.sink = SamplerReadbackSink()

    def payload(self) -> dict[str, Any]:
        """Build the wire payload. Nothing recorded means the path was not covered."""
        values = self.sink._values
        if values is None:
            return {
                "schema": SCHEMA_VERSION,
                "source": SOURCE,
                "values": {},
                "unknown": list(READBACK_FIELDS),
                "reason": self.sink._reason or REASON_PATH_NOT_COVERED,
            }
        return {
            "schema": SCHEMA_VERSION,
            "source": SOURCE,
            "values": dict(values),
            "unknown": [f for f in READBACK_FIELDS if f not in values],
            "reason": None,
        }


def record_constructed(
    sink: SamplerReadbackSink | None,
    constructed: Mapping[str, Any],
    *,
    reason: str | None = None,
) -> None:
    """Report constructed values, or decline with ``reason`` when the path is not covered."""
    if sink is None:
        return
    if reason is None:
        sink(constructed)
    else:
        sink.decline(reason)


def readback_kwargs(sink: SamplerReadbackSink | None) -> dict[str, Any]:
    """Keyword arguments that forward a sink to a covered engine call."""
    return {} if sink is None else {SAMPLER_READBACK_KWARG: sink}


def omit_absent_readback(data: dict[str, Any]) -> dict[str, Any]:
    """Drop the extension key when it is absent so unopted responses are unchanged."""
    if data.get("sampling_readback") is None:
        data.pop("sampling_readback", None)
    return data
