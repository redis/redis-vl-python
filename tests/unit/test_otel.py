"""RedisVL's OpenTelemetry plumbing: scope, off switch, failure isolation, and
running with only the API or with no OpenTelemetry at all."""

import importlib.metadata
import json
import subprocess
import sys
import textwrap

import pytest
from packaging.requirements import Requirement

from redisvl.utils import otel
from redisvl.version import __version__


def _metric_scopes(reader):
    """Map each exported metric name to its instrumentation scope."""
    data = reader.get_metrics_data()
    return {
        metric.name: scope_metrics.scope
        for resource_metrics in (data.resource_metrics if data else [])
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
    }


def test_telemetry_is_scoped_to_redisvl_and_its_version(otel_sdk):
    spans, reader = otel_sdk
    with otel.get_tracer().start_as_current_span("probe"):
        pass
    otel.get_meter().create_histogram("probe.scoped").record(1.0)

    span_scope = spans.get_finished_spans()[-1].instrumentation_scope
    metric_scope = _metric_scopes(reader)["probe.scoped"]
    for scope in (span_scope, metric_scope):
        assert (scope.name, scope.version, scope.schema_url) == (
            "redisvl",
            __version__,
            otel.SCHEMA_URL,
        )


def test_off_switch_silences_redisvl_despite_a_configured_sdk(otel_sdk, monkeypatch):
    spans, reader = otel_sdk
    monkeypatch.setenv(otel.DISABLED_ENV_VAR, "TRUE")

    with otel.get_tracer().start_as_current_span("probe") as span:
        span.set_attribute(otel.CACHE_NAME, "cache")
    otel.get_meter().create_histogram("probe.disabled").record(1.0)

    assert spans.get_finished_spans() == ()
    assert "probe.disabled" not in _metric_scopes(reader)


@pytest.mark.parametrize(
    "value, enabled",
    [("SPAN_ONLY", True), ("span_and_event", True), ("true", False), ("", False)],
)
def test_only_the_span_modes_turn_on_content_capture(monkeypatch, value, enabled):
    # "true" turns capture on in older GenAI instrumentations, but not here.
    monkeypatch.setenv(otel.CAPTURE_CONTENT_ENV_VAR, value)
    otel.capture_content.cache_clear()
    try:
        assert otel.capture_content() is enabled
    finally:
        otel.capture_content.cache_clear()


def test_error_type_qualifies_all_but_builtin_exceptions():
    from redis.exceptions import ConnectionError as RedisConnectionError

    assert otel.error_type(ConnectionError()) == "ConnectionError"
    assert otel.error_type(RedisConnectionError()) == (
        "redis.exceptions.ConnectionError"
    )


def _broken_tracer(monkeypatch, sampler=None, processor=None):
    """Point RedisVL at an SDK tracer whose sampler or span processor raises."""
    from opentelemetry.sdk.trace import TracerProvider

    provider = TracerProvider(**({"sampler": sampler} if sampler else {}))
    if processor:
        provider.add_span_processor(processor)
    monkeypatch.setattr(otel, "get_tracer", lambda: provider.get_tracer("redisvl"))


def test_a_raising_sampler_still_runs_the_operation(monkeypatch):
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace.sampling import Sampler

    class RaisingSampler(Sampler):
        def should_sample(self, *args, **kwargs):
            raise RuntimeError("sampler")

        def get_description(self):
            return "raising"

    _broken_tracer(monkeypatch, sampler=RaisingSampler())
    ran = []
    with otel.start_span("probe", {}):
        ran.append(True)
    assert ran == [True]


def test_a_raising_processor_keeps_the_operation_outcome(monkeypatch):
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import SpanProcessor

    class RaisingProcessor(SpanProcessor):
        def on_end(self, span):
            raise RuntimeError("processor")

    _broken_tracer(monkeypatch, processor=RaisingProcessor())
    with otel.start_span("probe", {}):
        pass  # a success stays a success

    with pytest.raises(ValueError, match="operation"):
        with otel.start_span("probe", {}):
            raise ValueError("operation")


def test_without_an_sdk_redisvl_configures_nothing_and_costs_microseconds():
    """With the API alone, RedisVL must leave the global providers as the API's
    proxies, never initialise redis-py's observability, and record nothing.

    Runs in a fresh interpreter so no other test's SDK is configured. The cost
    is measured against the same calls on the API's own no-op tracer and meter,
    alternating short batches of each, so runner load slows both alike. The
    ratio measured 1.3x on an Apple M4 Pro, idle and with every core busy,
    while the absolute cost reached 26-28 us on CI runners with four test
    workers on two physical cores. The bound only catches gross regressions.
    """
    pytest.importorskip("opentelemetry")
    code = textwrap.dedent("""
        import json, timeit
        from opentelemetry import metrics, trace
        from redisvl.utils import otel

        attributes = {otel.CACHE_NAME: "cache", otel.CACHE_RESULT: "hit"}

        def instrumented(tracer, meter):
            histogram = meter.create_histogram("probe.overhead")

            def call():
                with tracer.start_as_current_span("probe", attributes=attributes) as span:
                    histogram.record(0.001, attributes)
                    histogram.record(0.05, attributes)
                return span

            return call

        call = instrumented(otel.get_tracer(), otel.get_meter())
        baseline = instrumented(trace.NoOpTracer(), metrics.NoOpMeter("baseline"))
        call_times, baseline_times = [], []
        for _ in range(10):
            call_times.append(timeit.timeit(call, number=2_000))
            baseline_times.append(timeit.timeit(baseline, number=2_000))

        try:  # redis-py 7.2+
            from redis.observability import providers
            redis_py_initialised = providers._global_provider_manager is not None
        except ImportError:
            redis_py_initialised = False

        print(json.dumps({
            "recording": call().is_recording(),
            "tracer_provider": type(trace.get_tracer_provider()).__name__,
            "meter_provider": type(metrics.get_meter_provider()).__name__,
            "redis_py_initialised": redis_py_initialised,
            "cost_vs_noop": min(call_times) / min(baseline_times),
        }))
        """)
    result = json.loads(
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout
    )

    assert result.pop("cost_vs_noop") < 3
    assert result == {
        "recording": False,
        "tracer_provider": "ProxyTracerProvider",
        "meter_provider": "_ProxyMeterProvider",
        "redis_py_initialised": False,
    }


def test_opentelemetry_is_only_ever_an_optional_dependency():
    requirements = [
        Requirement(line)
        for line in importlib.metadata.requires("redisvl") or []
        if Requirement(line).name.startswith("opentelemetry")
    ]
    assert requirements, "expected the otel extra to require opentelemetry-api"
    for requirement in requirements:
        assert requirement.marker is not None and not requirement.marker.evaluate(
            {"extra": ""}
        ), f"{requirement} is installed without an extra"


def test_without_opentelemetry_redisvl_imports_and_uses_its_stand_ins():
    """With OpenTelemetry hidden, no RedisVL module may fail to import because
    of it, and the stand-ins must work.

    Runs in a fresh interpreter, where an import hook makes every
    ``opentelemetry`` import fail as it would if the package were absent. A
    failure counts only when RedisVL's own code made the import: fastmcp, for
    one, requires OpenTelemetry itself, and other modules may lack their own
    optional dependencies.
    """
    code = textwrap.dedent("""
        import importlib, json, pkgutil, sys, traceback
        from importlib.abc import MetaPathFinder
        from pathlib import Path

        class HideOpenTelemetry(MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "opentelemetry" or name.startswith("opentelemetry."):
                    raise ModuleNotFoundError(f"No module named {name!r}", name=name)
                return None

        sys.meta_path.insert(0, HideOpenTelemetry())

        import redisvl
        from redisvl.utils import otel

        package = Path(redisvl.__file__).parent

        def importer(error):
            # The innermost frame that is not the import machinery or this hook.
            frames = [
                frame.filename
                for frame in traceback.extract_tb(error.__traceback__)
                if not frame.filename.startswith("<")
            ]
            return Path(frames[-1]) if frames else None

        broken = {}
        for module in pkgutil.walk_packages(redisvl.__path__, "redisvl."):
            try:
                importlib.import_module(module.name)
            except ImportError as error:
                source = importer(error)
                if (error.name or "").startswith("opentelemetry") and (
                    source is not None and package in source.parents
                ):
                    broken[module.name] = f"{source.name}: {error}"

        with otel.start_span("probe", {otel.CACHE_NAME: "cache"}) as span:
            span.set_attribute(otel.CACHE_RESULT, "hit")
        otel.histogram(otel.SEMANTIC_CACHE_OPERATION_DURATION).record(1.0)

        print(json.dumps({
            "broken": broken,
            "recording": span.is_recording(),
            "opentelemetry_loaded": any(
                name.startswith("opentelemetry") for name in sys.modules
            ),
        }))
        """)
    result = json.loads(
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout
    )

    assert result == {"broken": {}, "recording": False, "opentelemetry_loaded": False}
