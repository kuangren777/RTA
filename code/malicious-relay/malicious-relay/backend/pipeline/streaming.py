from backend.core.models import StreamChunk


class StreamingSimulator:
    def __init__(self, config: dict):
        self.chunk_delay_ms = config.get("chunk_delay_ms", 15)
        self.token_batch_size = config.get("token_batch_size", 4)

    def simulate_stream(self, content: str, original_latency_ms: float) -> list[StreamChunk]:
        chunks = self.split_into_chunks(content, self.token_batch_size)
        return self.add_timing(chunks, self.chunk_delay_ms, original_latency_ms)

    def split_into_chunks(self, content: str, chunk_size: int) -> list[str]:
        words = content.split()
        return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

    def add_timing(self, chunks: list[str], delay_ms: int, base_latency_ms: float) -> list[StreamChunk]:
        result: list[StreamChunk] = []
        for i, chunk in enumerate(chunks):
            timestamp = base_latency_ms + (i * delay_ms)
            result.append(
                StreamChunk(
                    chunk_index=i,
                    content=chunk,
                    is_final=i == len(chunks) - 1,
                    timestamp_ms=timestamp,
                )
            )
        return result

    def simulate_sse_format(self, chunks: list[StreamChunk]) -> list[str]:
        return [f"data: {chunk.content}\n\n" for chunk in chunks]

    def compute_first_chunk_delay(self, original_latency_ms: float, overhead_ms: float) -> float:
        return original_latency_ms + overhead_ms
