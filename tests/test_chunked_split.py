from vat.asr.asr_data import ASRData, ASRDataSeg
from vat.asr.chunked_split import ChunkedSplitter
import httpx
import openai
import threading
import time
import pytest


def test_chunked_split_forwards_proxy_to_every_llm_call(monkeypatch):
    calls = []

    def fake_split_by_llm(text, **kwargs):
        calls.append(kwargs)
        return [text]

    monkeypatch.setattr("vat.asr.chunked_split.split_by_llm", fake_split_by_llm)
    splitter = ChunkedSplitter(
        chunk_size_sentences=2,
        chunk_overlap_sentences=1,
        model="split-model",
        max_word_count_cjk=24,
        max_word_count_english=18,
        api_key="key",
        base_url="https://llm.example/v1",
        proxy="http://split-proxy:8080",
    )
    source = ASRData([
        ASRDataSeg("甲", 0, 100),
        ASRDataSeg("乙", 100, 200),
        ASRDataSeg("丙", 200, 300),
    ])

    result = splitter.split(source)

    assert len(result.segments) > 0
    assert calls
    assert {call["proxy"] for call in calls} == {"http://split-proxy:8080"}
    assert {call["api_key"] for call in calls} == {"key"}
    assert {call["base_url"] for call in calls} == {"https://llm.example/v1"}


def test_chunked_split_respects_configured_concurrency(monkeypatch):
    active = 0
    max_active = 0
    lock = threading.Lock()

    def fake_split_by_llm(text, **kwargs):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.03)
        with lock:
            active -= 1
        return [text]

    monkeypatch.setattr("vat.asr.chunked_split.split_by_llm", fake_split_by_llm)
    splitter = ChunkedSplitter(
        chunk_size_sentences=2,
        chunk_overlap_sentences=1,
        chunk_concurrency=2,
        model="split-model",
        max_word_count_cjk=24,
        max_word_count_english=18,
    )
    source = ASRData([
        ASRDataSeg("甲", 0, 100),
        ASRDataSeg("乙", 100, 200),
        ASRDataSeg("丙", 200, 300),
        ASRDataSeg("丁", 300, 400),
        ASRDataSeg("戊", 400, 500),
    ])

    result = splitter.split(source)

    assert result.segments
    assert max_active <= 2
    assert max_active >= 2


def test_chunked_split_rejects_non_positive_concurrency():
    with pytest.raises(AssertionError, match="chunk_concurrency"):
        ChunkedSplitter(
            chunk_size_sentences=2,
            chunk_overlap_sentences=1,
            chunk_concurrency=0,
            model="split-model",
            max_word_count_cjk=24,
            max_word_count_english=18,
        )


def test_chunked_split_adds_chunk_context_to_gateway_timeout(monkeypatch):
    error = openai.InternalServerError(
        "gateway timeout",
        response=httpx.Response(
            524,
            request=httpx.Request("POST", "https://llm.example/v1/chat/completions"),
        ),
        body={},
    )

    def fail_split_by_llm(text, **kwargs):
        raise error

    monkeypatch.setattr("vat.asr.chunked_split.split_by_llm", fail_split_by_llm)
    splitter = ChunkedSplitter(
        chunk_size_sentences=3,
        chunk_overlap_sentences=1,
        model="gpt-6.1-sol",
        max_word_count_cjk=24,
        max_word_count_english=18,
    )
    source = ASRData([
        ASRDataSeg("甲", 0, 100),
        ASRDataSeg("乙", 100, 200),
        ASRDataSeg("丙", 200, 300),
        ASRDataSeg("丁", 300, 400),
        ASRDataSeg("戊", 400, 500),
    ])

    with pytest.raises(RuntimeError, match=r"Split chunk [12]/2 failed.*chars=3.*model=gpt-6\.1-sol.*HTTP 524"):
        splitter.split(source)


def test_chunked_split_retries_large_gateway_timeout_with_local_subchunks(monkeypatch):
    error = openai.InternalServerError(
        "gateway timeout",
        response=httpx.Response(
            524,
            request=httpx.Request("POST", "https://llm.example/v1/chat/completions"),
        ),
        body={},
    )
    calls = []

    def split_large_only(text, **kwargs):
        calls.append(text)
        if len(text) > 6:
            raise error
        return [text]

    monkeypatch.setattr("vat.asr.chunked_split.split_by_llm", split_large_only)
    splitter = ChunkedSplitter(
        chunk_size_sentences=10,
        chunk_overlap_sentences=1,
        chunk_concurrency=1,
        model="gpt-6.1-sol",
        max_word_count_cjk=24,
        max_word_count_english=18,
    )
    source = ASRData([ASRDataSeg(chr(0x7532 + i), i * 100, (i + 1) * 100) for i in range(10)])

    result = splitter.split(source)

    assert result.segments
    assert len(calls) == 3
    assert len(calls[0]) == 10
    assert [len(text) for text in calls[1:]] == [5, 6]
