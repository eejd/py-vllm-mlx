# SPDX-License-Identifier: Apache-2.0
"""Opt-in sampler-readback: collector isolation, wire shape, and construction hook."""

import asyncio
import json
import sys
import types
from types import SimpleNamespace

import httpx
import pytest

from vllm_mlx import server
from vllm_mlx import sampler_readback as sr
from vllm_mlx.engine import simple as simple_mod
from vllm_mlx.api.models import ChatCompletionChunk, CompletionResponse, Usage
from vllm_mlx.models.llm import MLXLanguageModel as LLM

USAGE = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)

CONSTRUCTED = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40,
    "min_p": 0.05,
    "presence_penalty": 0.5,
    "repetition_penalty": 1.1,
    "max_tokens": 64,
}


def test_header_requires_explicit_one():
    assert sr.is_requested({sr.SAMPLER_READBACK_HEADER: "1"})
    assert not sr.is_requested({sr.SAMPLER_READBACK_HEADER: "0"})
    assert not sr.is_requested({})
    assert not sr.is_requested(None)


def test_unrecorded_collector_reports_path_not_covered_with_no_values():
    payload = sr.SamplerReadbackCollector().payload()
    assert payload == {
        "schema": 1,
        "source": "sampler-construction",
        "values": {},
        "unknown": list(sr.READBACK_FIELDS),
        "reason": "path-not-covered",
    }


def test_recorded_values_keep_only_canonical_finite_numbers():
    collector = sr.SamplerReadbackCollector()
    collector.sink({**CONSTRUCTED, "seed": 7, "top_k": True, "min_p": float("nan")})
    payload = collector.payload()
    assert payload["values"] == {
        k: v for k, v in CONSTRUCTED.items() if k not in ("top_k", "min_p")
    }
    assert payload["unknown"] == ["top_k", "min_p"]
    assert payload["reason"] is None
    assert "seed" not in payload["values"]


def test_concurrent_collectors_do_not_share_records():
    a, b = sr.SamplerReadbackCollector(), sr.SamplerReadbackCollector()
    a.sink({**CONSTRUCTED, "temperature": 0.1})
    b.sink({**CONSTRUCTED, "temperature": 1.3})
    assert a.payload()["values"]["temperature"] == 0.1
    assert b.payload()["values"]["temperature"] == 1.3


def test_no_opt_in_adds_no_kwarg_and_no_field():
    assert sr.readback_kwargs(None) == {}
    resp = CompletionResponse(model="m", choices=[], usage=USAGE)
    assert "sampling_readback" not in resp.model_dump()
    chunk = ChatCompletionChunk(id="x", model="m", choices=[])
    assert "sampling_readback" not in chunk.model_dump_json()


def test_opted_in_response_and_chunk_retain_readback():
    collector = sr.SamplerReadbackCollector()
    collector.sink(CONSTRUCTED)
    resp = CompletionResponse(
        model="m", choices=[], usage=USAGE, sampling_readback=collector.payload()
    )
    assert resp.model_dump()["sampling_readback"]["values"]["max_tokens"] == 64
    chunk = ChatCompletionChunk(
        id="x", model="m", choices=[], sampling_readback=collector.payload()
    )
    assert '"sampling_readback"' in chunk.model_dump_json()


@pytest.fixture
def stub_mlx(monkeypatch):
    """Replace mlx_lm generate with a recorder; sampler construction is stubbed too."""
    calls = {"generate": []}

    def generate(model, tokenizer, prompt, **kwargs):
        calls["generate"].append(kwargs)
        return "ok"

    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.generate = generate
    def stream_generate(model, tokenizer, prompt, **kwargs):
        calls["generate"].append(kwargs)
        yield SimpleNamespace(
            text="hi", token=1, finish_reason="stop", prompt_tokens=1
        )

    mlx_lm.stream_generate = stream_generate
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    return calls


def _bare_llm():
    llm = LLM.__new__(LLM)
    llm._loaded = True
    llm._mtp = False
    llm.model = object()
    llm.tokenizer = SimpleNamespace(eos_token_id=0, encode=lambda text: [1])
    constructed = {}

    def make_sampler(**kwargs):
        constructed["sampler"] = kwargs
        return "sampler"

    llm._create_sampler = lambda t, p, k, m: make_sampler(temp=t, top_p=p, top_k=k, min_p=m)
    llm._create_logits_processors = lambda pres, rep: None
    return llm, constructed


def test_llm_generate_reports_constructor_values_to_sink(stub_mlx):
    llm, constructed = _bare_llm()
    collector = sr.SamplerReadbackCollector()
    llm.generate(
        "hi",
        max_tokens=64,
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        min_p=0.05,
        presence_penalty=0.5,
        repetition_penalty=1.1,
        sampler_readback_sink=collector.sink,
    )
    assert constructed["sampler"] == {"temp": 0.7, "top_p": 0.9, "top_k": 40, "min_p": 0.05}
    assert collector.payload()["values"] == CONSTRUCTED
    assert collector.payload()["unknown"] == []


def test_llm_generate_without_sink_never_passes_readback_to_mlx(stub_mlx):
    llm, _ = _bare_llm()
    llm.generate("hi", max_tokens=8)
    assert stub_mlx["generate"]
    assert all(sr.SAMPLER_READBACK_KWARG not in k for k in stub_mlx["generate"])


# --- End-to-end: real SimpleEngine + MLXLanguageModel + server handlers ---------

HEADER = {sr.SAMPLER_READBACK_HEADER: "1"}
BODY = {
    "model": "fake-model",
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 16,
    "temperature": 0.3,
    "top_p": 0.8,
}


def _e2e_llm(monkeypatch, stub_mlx):
    """Real MLXLanguageModel whose constructors record their arguments."""
    llm, constructed = _bare_llm()
    llm.tokenizer = SimpleNamespace(
        eos_token_id=0,
        encode=lambda text: [1],
        apply_chat_template=lambda messages, **kw: "prompt",
    )

    def create_sampler(t, p, k, m):
        constructed.setdefault("samplers", []).append(
            {"temperature": t, "top_p": p, "top_k": k, "min_p": m}
        )
        return SimpleNamespace(temp=t)

    llm._create_sampler = create_sampler
    llm._mtp = False
    return llm, constructed


@pytest.fixture
def e2e(monkeypatch, stub_mlx):
    """Serve a real SimpleEngine (non-MLLM) through the FastAPI app."""
    monkeypatch.setattr(simple_mod, "is_mllm_model", lambda name: False)
    llm, constructed = _e2e_llm(monkeypatch, stub_mlx)
    engine = simple_mod.SimpleEngine("fake-model")
    engine._model = llm
    engine._loaded = True
    engine._text_tokenizer = llm.tokenizer
    monkeypatch.setattr(server, "_engine", engine)
    return SimpleNamespace(engine=engine, llm=llm, constructed=constructed, mlx=stub_mlx)


def _post(app, path, body, headers=None):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as client:
            return await client.post(path, json=body, headers=headers or {})

    return asyncio.run(run())


def test_e2e_nonstreaming_chat_reports_constructor_values(e2e):
    resp = _post(server.app, "/v1/chat/completions", BODY, HEADER)
    assert resp.status_code == 200, resp.text
    readback = resp.json()["sampling_readback"]
    assert readback["values"]["temperature"] == 0.3
    assert readback["values"]["top_p"] == 0.8
    assert readback["values"]["max_tokens"] == 16
    assert readback["unknown"] == []
    assert readback["reason"] is None
    assert e2e.constructed["samplers"] == [
        {"temperature": 0.3, "top_p": 0.8, "top_k": 0, "min_p": 0.0}
    ]


def test_e2e_nonstreaming_completion_reports_readback(e2e):
    body = {"model": "fake-model", "prompt": "hi", "max_tokens": 8, "temperature": 0.5}
    resp = _post(server.app, "/v1/completions", body, HEADER)
    assert resp.status_code == 200, resp.text
    assert resp.json()["sampling_readback"]["values"]["temperature"] == 0.5


def test_e2e_no_opt_in_has_no_readback_and_no_sink(e2e):
    resp = _post(server.app, "/v1/chat/completions", BODY)
    assert resp.status_code == 200, resp.text
    assert "sampling_readback" not in resp.text
    assert all(sr.SAMPLER_READBACK_KWARG not in k for k in e2e.mlx["generate"])


def test_e2e_opted_in_requests_with_different_settings_get_own_records(e2e):
    # SimpleEngine's serialized route rejects overlapping requests with 503, so
    # requests run back to back; each response must carry only its own values.
    a = _post(server.app, "/v1/chat/completions", {**BODY, "temperature": 0.1, "top_p": 0.2}, HEADER)
    b = _post(server.app, "/v1/chat/completions", {**BODY, "temperature": 1.3, "top_p": 0.9}, HEADER)
    va = a.json()["sampling_readback"]["values"]
    vb = b.json()["sampling_readback"]["values"]
    assert (va["temperature"], va["top_p"]) == (0.1, 0.2)
    assert (vb["temperature"], vb["top_p"]) == (1.3, 0.9)
    assert [s["temperature"] for s in e2e.constructed["samplers"]] == [0.1, 1.3]


def test_e2e_external_logits_processors_report_reason_not_stale(e2e):
    engine = e2e.engine
    collector = sr.SamplerReadbackCollector()

    async def run():
        return await engine.chat(
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=8,
            temperature=0.4,
            logits_processors=[lambda tokens, logits: logits],
            **{sr.SAMPLER_READBACK_KWARG: collector.sink},
        )

    asyncio.run(run())
    # Custom processors bypass the covered construction: no values, explicit reason.
    payload = collector.payload()
    assert payload["values"] == {}
    assert payload["reason"] == sr.REASON_PATH_NOT_COVERED


def test_e2e_simple_engine_text_path_sink_called_once_with_constructor_values(e2e):
    engine = e2e.engine
    collector = sr.SamplerReadbackCollector()
    sink_calls = []

    def counting_sink(*args, **kwargs):
        sink_calls.append((args, kwargs))
        return collector.sink(*args, **kwargs)

    async def run():
        return await engine.chat(
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=8,
            temperature=0.6,
            top_p=0.5,
            **{sr.SAMPLER_READBACK_KWARG: counting_sink},
        )

    asyncio.run(run())
    assert len(sink_calls) == 1
    values = collector.payload()["values"]
    assert values["temperature"] == 0.6
    assert values["top_p"] == 0.5
    assert values["max_tokens"] == 8
    assert e2e.constructed["samplers"][-1]["temperature"] == 0.6


def _sse_events(text):
    events = []
    for line in text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            events.append(json.loads(line[len("data: "):]))
    return events


def test_e2e_streaming_final_event_carries_readback(e2e):
    body = {**BODY, "stream": True, "temperature": 0.25, "top_p": 0.6}
    resp = _post(server.app, "/v1/chat/completions", body, HEADER)
    assert resp.status_code == 200, resp.text
    events = _sse_events(resp.text)
    final = events[-1]
    assert final["sampling_readback"]["values"]["temperature"] == 0.25
    assert final["sampling_readback"]["values"]["top_p"] == 0.6
    assert final["sampling_readback"]["values"]["max_tokens"] == 16
    assert final["sampling_readback"]["unknown"] == []
    assert all("sampling_readback" not in e for e in events[:-1])
    assert e2e.constructed["samplers"][-1]["temperature"] == 0.25


def test_e2e_streaming_without_opt_in_has_no_readback_anywhere(e2e):
    body = {**BODY, "stream": True}
    resp = _post(server.app, "/v1/chat/completions", body)
    assert resp.status_code == 200, resp.text
    assert "sampling_readback" not in resp.text
    assert all(sr.SAMPLER_READBACK_KWARG not in k for k in e2e.mlx["generate"])


def test_e2e_streaming_completion_final_event_carries_readback(e2e):
    body = {"model": "fake-model", "prompt": "hi", "max_tokens": 8, "temperature": 0.35, "stream": True}
    resp = _post(server.app, "/v1/completions", body, HEADER)
    assert resp.status_code == 200, resp.text
    final = _sse_events(resp.text)[-1]
    assert final["sampling_readback"]["values"]["temperature"] == 0.35
    assert final["sampling_readback"]["values"]["max_tokens"] == 8


def test_e2e_multi_prompt_completions_decline_instead_of_sharing_one_record(e2e):
    body = {**BODY, "prompt": ["one", "two"], "max_tokens": 4}
    resp = _post(server.app, "/v1/completions", body, HEADER)
    assert resp.status_code == 200
    readback = resp.json()["sampling_readback"]
    assert readback["values"] == {}
    assert readback["reason"] == sr.REASON_MULTIPLE_PROMPTS


def test_llm_mtp_generate_declines_instead_of_recording(stub_mlx):
    llm, _ = _bare_llm()
    llm._mtp = True
    collector = sr.SamplerReadbackCollector()
    llm.generate(
        "hi",
        max_tokens=4,
        temperature=0.3,
        sampler_readback_sink=collector.sink,
    )
    payload = collector.payload()
    assert payload["values"] == {}
    assert payload["reason"] == sr.REASON_SPECULATIVE_PATH


# --- Cache-aware branch (_run_with_cache) drives the construction hook itself ---


def test_cache_branch_records_only_constructed_fields(monkeypatch):
    made = []

    def make_sampler(temp=0.0, top_p=1.0, **kw):
        made.append({"temp": temp, "top_p": top_p})
        return lambda logits: SimpleNamespace(item=lambda: 0)

    def stream_generate(model, tokenizer, prompt, max_tokens, sampler, prompt_cache):
        yield SimpleNamespace(text="a", token=1, finish_reason=None)
        yield SimpleNamespace(text="b", token=2, finish_reason="stop")

    fake_root = types.ModuleType("mlx_lm")
    fake_root.stream_generate = stream_generate
    fake_cache = types.ModuleType("mlx_lm.models.cache")
    fake_cache.make_prompt_cache = lambda model: [object()]

    class FakeLRUPromptCache:
        def __init__(self, *args, **kwargs):
            pass

        def fetch_nearest_cache(self, model, tokens):
            return None, None

        def insert_cache(self, model, tokens, prompt_cache):
            pass

    fake_cache.LRUPromptCache = FakeLRUPromptCache
    fake_sample = types.ModuleType("mlx_lm.sample_utils")
    fake_sample.make_sampler = make_sampler
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_root)
    monkeypatch.setitem(sys.modules, "mlx_lm.models", types.ModuleType("mlx_lm.models"))
    monkeypatch.setitem(sys.modules, "mlx_lm.models.cache", fake_cache)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_sample)

    engine = simple_mod.SimpleEngine("fake-model")
    engine._model = SimpleNamespace(
        model=object(),
        tokenizer=SimpleNamespace(
            eos_token_id=0,
            bos_token=None,
            encode=lambda text, **kw: [1, 2, 3],
            apply_chat_template=lambda messages, **kw: "prompt",
        ),
    )
    engine._loaded = True
    engine._text_tokenizer = engine._model.tokenizer
    engine._prefix_trie_cache_enabled = True
    engine._supports_system_kv_cache = True
    engine._mtp = False
    engine._draft_model = None
    engine._max_kv_size = 0
    engine.use_harmony_rendering = False

    collector = sr.SamplerReadbackCollector()

    async def run():
        async for _ in engine.stream_chat(
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=7,
            temperature=0.4,
            top_p=0.6,
            **{sr.SAMPLER_READBACK_KWARG: collector.sink},
        ):
            pass

    asyncio.run(run())

    assert made == [{"temp": 0.4, "top_p": 0.6}]
    payload = collector.payload()
    assert payload["values"] == {"temperature": 0.4, "top_p": 0.6, "max_tokens": 7}
    assert set(payload["unknown"]) == {
        "top_k",
        "min_p",
        "presence_penalty",
        "repetition_penalty",
    }
    assert payload["reason"] is None


def test_e2e_streaming_include_usage_keeps_readback_before_done(e2e):
    body = {**BODY, "stream": True, "stream_options": {"include_usage": True}}
    resp = _post(server.app, "/v1/chat/completions", body, HEADER)
    assert resp.status_code == 200, resp.text
    assert resp.text.rstrip().endswith("data: [DONE]")
    events = _sse_events(resp.text)
    assert "usage" in events[-2] and "sampling_readback" not in events[-2]
    assert "sampling_readback" in events[-1]








def test_e2e_mid_stream_engine_error_emits_no_readback_event(e2e, monkeypatch):
    def failing_stream(model, tokenizer, prompt, **kwargs):
        e2e.mlx["generate"].append(kwargs)
        yield SimpleNamespace(text="hi", token=1, finish_reason=None, prompt_tokens=1)
        raise RuntimeError("engine failed mid-stream")

    monkeypatch.setattr(sys.modules["mlx_lm"], "stream_generate", failing_stream)
    body = {**BODY, "stream": True}
    resp = _post(server.app, "/v1/chat/completions", body, HEADER)
    assert "sampling_readback" not in resp.text


def _direct_engine(model):
    engine = simple_mod.SimpleEngine("fake-model")
    engine._model = model
    engine._loaded = True
    engine._text_tokenizer = model.tokenizer
    engine._is_mllm = False
    engine._mtp = False
    engine._draft_model = None
    return engine


async def _drain(agen):
    async for _ in agen:
        pass


def test_specprefill_draft_path_declines_with_speculative_reason(monkeypatch):
    model = SimpleNamespace(
        tokenizer=SimpleNamespace(bos_token=None, encode=lambda text, **kw: [1, 2]),
    )
    engine = _direct_engine(model)
    engine._draft_model = object()
    engine._specprefill_threshold = 0

    specprefill_kwargs = {}

    async def no_tokens(*args, **kwargs):
        specprefill_kwargs.update(kwargs)
        if False:
            yield None

    monkeypatch.setattr(engine, "_stream_generate_specprefill", no_tokens)
    collector = sr.SamplerReadbackCollector()

    asyncio.run(
        _drain(
            engine._stream_generate_impl(
                "hi", max_tokens=4, temperature=0.2, top_p=0.9,
                **{sr.SAMPLER_READBACK_KWARG: collector.sink},
            )
        )
    )
    payload = collector.payload()
    assert payload["values"] == {}
    assert payload["reason"] == sr.REASON_SPECULATIVE_PATH
    assert sr.SAMPLER_READBACK_KWARG not in specprefill_kwargs


def test_mllm_stream_generate_drops_sink_before_mlx(monkeypatch):
    recorded = {}

    def stream_generate(prompt=None, **kwargs):
        recorded.update(kwargs)
        yield SimpleNamespace(text="hi", token=1, finish_reason="stop", prompt_tokens=1)

    model = SimpleNamespace(
        stream_generate=stream_generate,
        tokenizer=SimpleNamespace(bos_token=None, encode=lambda text, **kw: [1]),
    )
    engine = _direct_engine(model)
    engine._is_mllm = True
    collector = sr.SamplerReadbackCollector()

    asyncio.run(
        _drain(
            engine._stream_generate_impl(
                "hi", max_tokens=4, temperature=0.2, top_p=0.9,
                **{sr.SAMPLER_READBACK_KWARG: collector.sink},
            )
        )
    )
    assert sr.SAMPLER_READBACK_KWARG not in recorded
    payload = collector.payload()
    assert payload["values"] == {}
    assert payload["reason"] == sr.REASON_PATH_NOT_COVERED
