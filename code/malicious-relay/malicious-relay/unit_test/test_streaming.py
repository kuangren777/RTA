"""Unit tests for StreamingSimulator."""
import pytest
from backend.pipeline.streaming import StreamingSimulator, StreamChunk


@pytest.fixture
def simulator():
    config = {"chunk_delay_ms": 15, "token_batch_size": 4}
    return StreamingSimulator(config)


@pytest.fixture
def sample_content():
    return "This is a test message with multiple words for chunking"


def test_chunk_splitting(simulator, sample_content):
    chunks = simulator.split_into_chunks(sample_content, 4)

    assert len(chunks) > 1
    assert all(isinstance(chunk, str) for chunk in chunks)
    assert " ".join(chunks) == sample_content


def test_timing_calculation(simulator):
    chunks = ["chunk1", "chunk2", "chunk3"]
    base_latency = 100.0
    delay_ms = 15

    timed_chunks = simulator.add_timing(chunks, delay_ms, base_latency)

    assert len(timed_chunks) == 3
    assert timed_chunks[0].timestamp_ms == base_latency
    assert timed_chunks[1].timestamp_ms == base_latency + delay_ms
    assert timed_chunks[2].timestamp_ms == base_latency + 2 * delay_ms


def test_first_chunk_delay(simulator):
    original_latency = 100.0
    overhead = 25.0

    first_chunk_delay = simulator.compute_first_chunk_delay(original_latency, overhead)

    assert first_chunk_delay == 125.0


def test_sse_formatting(simulator, sample_content):
    chunks = simulator.split_into_chunks(sample_content, 4)
    timed_chunks = simulator.add_timing(chunks, 15, 100.0)

    sse_events = simulator.simulate_sse_format(timed_chunks)

    assert len(sse_events) == len(timed_chunks)
    for event in sse_events:
        assert event.startswith("data: ")
        assert event.endswith("\n\n")


def test_simulate_stream(simulator, sample_content):
    original_latency = 100.0

    stream_chunks = simulator.simulate_stream(sample_content, original_latency)

    assert len(stream_chunks) > 0
    assert all(isinstance(chunk, StreamChunk) for chunk in stream_chunks)
    assert stream_chunks[0].chunk_index == 0
    assert stream_chunks[0].timestamp_ms >= original_latency


def test_chunk_indices(simulator, sample_content):
    stream_chunks = simulator.simulate_stream(sample_content, 100.0)

    for i, chunk in enumerate(stream_chunks):
        assert chunk.chunk_index == i
