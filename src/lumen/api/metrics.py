"""Minimal Prometheus text exposition, without the client library.

Counters, gauges and histograms are enough for this service, and a
dependency-free implementation keeps the image small. Label values are
escaped as the exposition format requires and output is sorted, so tests
can assert on exact lines.
"""

from __future__ import annotations

import threading
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field

Labels = tuple[tuple[str, str], ...]


def _labels(**kwargs: str) -> Labels:
    return tuple(sorted((k, str(v)) for k, v in kwargs.items()))


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _fmt(labels: Labels) -> str:
    return "{" + ",".join(f'{k}="{_escape(v)}"' for k, v in labels) + "}" if labels else ""


@dataclass
class Counter:
    name: str
    help: str
    values: dict[Labels, float] = field(default_factory=dict)

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        key = _labels(**labels)
        self.values[key] = self.values.get(key, 0.0) + amount

    def value(self, **labels: str) -> float:
        return self.values.get(_labels(**labels), 0.0)

    def render(self) -> list[str]:
        head = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} counter"]
        return head + [f"{self.name}{_fmt(k)} {v:g}" for k, v in sorted(self.values.items())]


@dataclass
class Gauge:
    name: str
    help: str
    values: dict[Labels, float] = field(default_factory=dict)

    def set(self, value: float, **labels: str) -> None:
        self.values[_labels(**labels)] = float(value)

    def render(self) -> list[str]:
        head = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} gauge"]
        return head + [f"{self.name}{_fmt(k)} {v:g}" for k, v in sorted(self.values.items())]


@dataclass
class Histogram:
    name: str
    help: str
    buckets: Sequence[float] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
    counts: dict[Labels, list[int]] = field(default_factory=dict)
    sums: dict[Labels, float] = field(default_factory=dict)

    def observe(self, value: float, **labels: str) -> None:
        key = _labels(**labels)
        counts = self.counts.setdefault(key, [0] * (len(self.buckets) + 1))
        counts[bisect_left(list(self.buckets), value)] += 1
        self.sums[key] = self.sums.get(key, 0.0) + value

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} histogram"]
        for key, counts in sorted(self.counts.items()):
            running = 0
            for bound, count in zip([*self.buckets, float("inf")], counts, strict=True):
                running += count
                le = "+Inf" if bound == float("inf") else f"{bound:g}"
                lines.append(f"{self.name}_bucket{_fmt((*key, ('le', le)))} {running}")
            lines.append(f"{self.name}_sum{_fmt(key)} {self.sums[key]:g}")
            lines.append(f"{self.name}_count{_fmt(key)} {running}")
        return lines


class MetricsRegistry:
    """The service's metrics, rendered in exposition format under one lock."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.http_requests = Counter("lumen_http_requests_total", "HTTP requests by method, route and status.")
        self.http_duration = Histogram("lumen_http_request_duration_seconds", "HTTP request latency by route.")
        self.inspections = Counter("lumen_inspections_total", "Images inspected by surface, detector and verdict.")
        self.inspection_seconds = Histogram("lumen_inspection_seconds", "Model time per image by detector.")
        self.rejected = Counter("lumen_rejected_uploads_total", "Uploads rejected before inspection, by reason.")
        self.unknown_surface = Counter(
            "lumen_unknown_surface_total", "Images the router could not place on any surface."
        )
        self.model_info = Gauge("lumen_model_info", "Loaded model bundle (value is always 1).")

    def render(self) -> str:
        with self.lock:
            parts = (
                self.http_requests, self.http_duration, self.inspections, self.inspection_seconds,
                self.rejected, self.unknown_surface, self.model_info,
            )  # fmt: skip
            return "\n".join(line for metric in parts for line in metric.render()) + "\n"
