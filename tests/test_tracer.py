from unittest.mock import MagicMock

import pytest
from opentelemetry.trace import NoOpTracer

from graphiti_core.tracer import NoOpSpan, OpenTelemetryTracer


def test_start_span_propagates_original_exception():
    tracer = OpenTelemetryTracer(NoOpTracer())
    error = ValueError('operation failed')

    with pytest.raises(ValueError) as caught, tracer.start_span('operation'):
        raise error

    assert caught.value is error


def test_start_span_falls_back_when_entering_span_fails():
    provider = MagicMock()
    provider.start_as_current_span.return_value.__enter__.side_effect = RuntimeError('span failed')

    with OpenTelemetryTracer(provider).start_span('operation') as span:
        assert isinstance(span, NoOpSpan)
