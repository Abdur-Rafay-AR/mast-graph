"""MAST-Graph: Graph-structural analysis of multi-agent LLM failure modes."""

from .constants import CAT1_MODES, CAT2_MODES, CAT3_MODES, METRIC_NAMES, MODES_14
from .parsers import FRAMEWORK_PARSERS, parse_trace_events

__all__ = [
    "CAT1_MODES",
    "CAT2_MODES",
    "CAT3_MODES",
    "FRAMEWORK_PARSERS",
    "METRIC_NAMES",
    "MODES_14",
    "compute_12_metrics",
    "extract_corpus_features",
    "parse_trace_events",
]


def __getattr__(name: str):
    if name in ("compute_12_metrics", "extract_corpus_features"):
        from .metrics import compute_12_metrics, extract_corpus_features

        return compute_12_metrics if name == "compute_12_metrics" else extract_corpus_features
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
