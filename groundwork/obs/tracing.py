"""Tracing: in-process spans (for the waterfall in every answer) with pinned `gen_ai.*` attribute names,
optionally mirrored to OpenTelemetry/OTLP when OTEL_EXPORTER_OTLP_ENDPOINT is set.

The OpenTelemetry GenAI semantic conventions are still in "Development" status, so the attribute names
Groundwork emits are pinned here in one place and covered by a test; a convention rename is then a
one-line, reviewed change instead of silent drift.
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

# ---- pinned attribute names (OTel GenAI semantic conventions, Development status)
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_REQUEST_TEMPERATURE = "gen_ai.request.temperature"
GEN_AI_REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
GEN_AI_AGENT_NAME = "gen_ai.agent.name"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_TOOL_CALL_ID = "gen_ai.tool.call.id"
GEN_AI_DATA_SOURCE_ID = "gen_ai.data_source.id"

PINNED_ATTRIBUTES = frozenset({
    GEN_AI_OPERATION_NAME, GEN_AI_PROVIDER_NAME, GEN_AI_REQUEST_MODEL, GEN_AI_RESPONSE_MODEL, GEN_AI_REQUEST_TEMPERATURE,
    GEN_AI_REQUEST_MAX_TOKENS, GEN_AI_USAGE_INPUT_TOKENS, GEN_AI_USAGE_OUTPUT_TOKENS, GEN_AI_RESPONSE_FINISH_REASONS,
    GEN_AI_AGENT_NAME, GEN_AI_TOOL_NAME, GEN_AI_TOOL_CALL_ID, GEN_AI_DATA_SOURCE_ID})

OP_CHAT = "chat"
OP_EXECUTE_TOOL = "execute_tool"
OP_INVOKE_AGENT = "invoke_agent"
OP_RETRIEVAL = "retrieval"
OP_EMBEDDINGS = "embeddings"


@dataclass
class Span:
    name: str
    start: float  # seconds, perf_counter
    end: float = 0.0
    attrs: dict = field(default_factory=dict)
    thread: str = ""
    parent: str = ""

    @property
    def ms(self) -> float:
        return (self.end - self.start) * 1000.0


class Trace:
    def __init__(self, name: str = "groundwork.ask"):
        self.name = name
        self.t0 = time.perf_counter()
        self.wall0 = time.time()
        self.spans: list[Span] = []
        self._lock = threading.Lock()
        self._tls = threading.local()

    @contextmanager
    def span(self, name: str, **attrs):
        sp = Span(name, time.perf_counter(), attrs=dict(attrs), thread=threading.current_thread().name)
        stack = getattr(self._tls, "stack", None)
        if stack is None:
            stack = self._tls.stack = []
        sp.parent = stack[-1].name if stack else ""
        stack.append(sp)
        try:
            yield sp
        finally:
            sp.end = time.perf_counter()
            stack.pop()
            with self._lock:
                self.spans.append(sp)

    def add(self, name: str, ms: float, **attrs) -> None:
        """Record a span measured elsewhere (e.g. a tool call timed by the gateway), ending now."""
        now = time.perf_counter()
        with self._lock:
            self.spans.append(Span(name, now - ms / 1000.0, now, dict(attrs), threading.current_thread().name))

    def total_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0

    def to_dict(self) -> dict:
        with self._lock:
            spans = sorted(self.spans, key=lambda s: s.start)
        lanes: dict[str, int] = {}
        out = []
        for s in spans:
            lane = lanes.setdefault(s.thread, len(lanes))
            out.append({"name": s.name, "start_ms": round((s.start - self.t0) * 1000, 2), "duration_ms": round(s.ms, 2),
                        "lane": lane, "parent": s.parent, "attrs": {k: v for k, v in s.attrs.items() if v is not None}})
        return {"name": self.name, "total_ms": round(self.total_ms(), 2), "spans": out}

    def export_otel(self) -> bool:
        """Mirror spans to OpenTelemetry when configured. Returns True if exported."""
        return export_spans_otel(self)


def _otel_tracer(exporter=None):
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
    except ImportError:
        return None, None
    provider = TracerProvider(resource=Resource.create({"service.name": "groundwork"}))
    if exporter is None:
        endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
        if not endpoint:
            return None, None
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        except ImportError:
            return None, None
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    else:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("groundwork"), provider


def export_spans_otel(trace: Trace, exporter=None) -> bool:
    tracer, provider = _otel_tracer(exporter)
    if tracer is None:
        return False
    base_ns = int(trace.wall0 * 1e9)
    root = tracer.start_span(trace.name, start_time=base_ns)
    from opentelemetry import trace as ot

    ctx = ot.set_span_in_context(root)
    for s in sorted(trace.spans, key=lambda s: s.start):
        start = base_ns + int((s.start - trace.t0) * 1e9)
        sp = tracer.start_span(s.name, context=ctx, start_time=start)
        for k, v in s.attrs.items():
            if v is not None:
                sp.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else str(v))
        sp.end(end_time=base_ns + int((s.end - trace.t0) * 1e9))
    root.end(end_time=base_ns + int(trace.total_ms() * 1e6))
    provider.force_flush()
    return True
