from __future__ import annotations

import json
import shutil
import sys
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from rag_portfolio import config, embeddings, ollama_provider
from rag_portfolio.config import (
    ConfigurationError,
    ExplicitAuthorizationRequired,
    LiveCallsDisabledError,
    Settings,
)
from rag_portfolio.generation import (
    GenerationError,
    OpenAIResponsesProvider,
    create_generation_provider,
)
from scripts import run_one_answer_review

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_FILE = Path(Settings().calibration_file)


class FixedEncoder:
    def encode(self, texts, **kwargs):
        return np.asarray(
            [[0.0, 1.0] if text == "Unrelated question" else [1.0, 0.0] for text in texts],
            dtype=np.float32,
        )


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda **kwargs: None)
    for key in (
        "RAG_ENABLE_LIVE_API", "RAG_GENERATION_PROVIDER", "OPENAI_API_KEY", "OPENAI_MODEL",
        "OPENAI_TIMEOUT_SECONDS", "ABSTENTION_CALIBRATION_FILE", "EMBEDDING_MODEL_NAME",
        "EMBEDDING_MODEL_REVISION", "RRF_CONSTANT", "RAG_CHUNKING_STRATEGY",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def transport(monkeypatch):
    connection = MagicMock()
    response = connection.getresponse.return_value.__enter__.return_value
    response.status = 200
    response.read.return_value = json.dumps({
        "done": True,
        "done_reason": "stop",
        "eval_count": 528,
        "message": {
            "content": " Grounded answer [S1]. ",
            "thinking": "Private reasoning [S99].",
        },
    }).encode()
    connect = Mock(return_value=connection)
    monkeypatch.setattr(ollama_provider, "HTTPConnection", connect)
    return connect, connection, response


def test_ollama_uses_one_direct_loopback_request(transport, monkeypatch):
    connect, connection, _ = transport
    monkeypatch.setenv("OLLAMA_HOST", "http://other.example:11434")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:8080")
    monkeypatch.setenv("RAG_GENERATION_PROVIDER", "ollama")
    monkeypatch.setenv("RAG_ENABLE_LIVE_API", "true")
    provider = create_generation_provider(Settings.from_environment(), True)

    assert provider.generate("grounded prompt") == "Grounded answer [S1]."
    connect.assert_called_once_with("127.0.0.1", 11434, timeout=120)
    connection.request.assert_called_once()
    method, path, body, headers = connection.request.call_args.args
    assert (method, path, headers) == ("POST", "/api/chat", {"Content-Type": "application/json"})
    assert json.loads(body) == {
        "model": "qwen3:4b",
        "messages": [{"role": "user", "content": "grounded prompt"}],
        "stream": False,
        "think": True,
        "options": {"num_predict": 600},
    }
    connection.close.assert_called_once()


@pytest.mark.parametrize(
    "status, body, failure",
    [
        (200, b"", ConnectionRefusedError("private detail")),
        (200, b"", TimeoutError("private detail")),
        (302, b"private detail", None),
        (500, b"private detail", None),
        (200, b"private detail", None),
        (200, b'{"done":true,"done_reason":"stop","message":', None),
        (200, b"\xff", None),
        (200, b'{"done":true,"done_reason":"stop","message":{"content":" "}}', None),
        (200, b'{"done":true,"done_reason":"stop","message":{"content":12}}', None),
    ],
    ids=[
        "connection", "timeout", "redirect", "http-error", "invalid-json", "partial-json",
        "invalid-encoding", "blank", "wrong-type",
    ],
)
def test_ollama_failures_are_safe_and_do_not_retry(transport, status, body, failure):
    connect, connection, response = transport
    connection.request.side_effect = failure
    response.status = status
    response.read.return_value = body

    with pytest.raises(GenerationError) as error:
        ollama_provider.OllamaProvider().generate("private prompt")
    assert "private" not in str(error.value)
    connect.assert_called_once()
    connection.request.assert_called_once()
    connection.close.assert_called_once()


@pytest.mark.parametrize(
    "completion, diagnostic",
    [
        ({}, "did not complete"),
        ({"done": True}, "did not complete"),
        ({"done": False, "done_reason": "stop"}, "did not complete"),
        ({"done": 1, "done_reason": "stop"}, "did not complete"),
        ({"done": True, "done_reason": "private detail"}, "did not complete"),
        ({"done": True, "done_reason": "length"}, "reached the output limit"),
    ],
)
def test_ollama_requires_confirmed_completion_even_if_text_has_a_citation(transport, completion, diagnostic):
    connect, connection, response = transport
    response.read.return_value = json.dumps({
        **completion, "message": {"content": "Partial answer [S1]."},
    }).encode()

    with pytest.raises(GenerationError, match=diagnostic) as error:
        ollama_provider.OllamaProvider().generate("prompt")
    assert "Partial answer" not in str(error.value)
    assert "private detail" not in str(error.value)
    connect.assert_called_once()
    connection.request.assert_called_once()
    connection.close.assert_called_once()


def test_ollama_rejects_incomplete_http_body(transport):
    connect, connection, response = transport
    response.read.side_effect = IncompleteRead(response.read.return_value, 10)

    with pytest.raises(GenerationError, match="request failed"):
        ollama_provider.OllamaProvider().generate("prompt")
    connect.assert_called_once()
    connection.request.assert_called_once()
    connection.close.assert_called_once()


def test_factory_defaults_to_openai_and_enforces_ollama_gates(transport, monkeypatch):
    connect, _, _ = transport
    settings = Settings.from_environment()
    assert settings.generation_provider == "openai"
    assert settings.live_api_enabled is False
    from_settings = Mock()
    monkeypatch.setattr(OpenAIResponsesProvider, "from_settings", from_settings)
    assert create_generation_provider(settings, True) is from_settings.return_value
    from_settings.assert_called_once_with(settings, True)

    with pytest.raises(LiveCallsDisabledError):
        create_generation_provider(Settings(generation_provider="ollama"), True)
    with pytest.raises(ExplicitAuthorizationRequired):
        create_generation_provider(Settings(live_api_enabled=True, generation_provider="ollama"), False)
    with pytest.raises(ConfigurationError, match="RAG_GENERATION_PROVIDER"):
        create_generation_provider(Settings(live_api_enabled=True, generation_provider="unknown"), True)
    connect.assert_not_called()


@pytest.fixture
def ollama_enabled(monkeypatch):
    monkeypatch.setenv("RAG_GENERATION_PROVIDER", "ollama")
    monkeypatch.setenv("RAG_ENABLE_LIVE_API", "true")


def start_app(monkeypatch):
    monkeypatch.setattr(embeddings, "load_embedding_model", lambda *_: FixedEncoder())
    app = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py"), default_timeout=10).run()
    app.button[0].click().run()
    assert not app.exception
    return app


def submit(app, question):
    app.text_input[0].set_value(question)
    app.button[1].click().run()
    assert not app.exception


def assert_status(app, status):
    assert any(caption.value.startswith(f"Status: {status} ·") for caption in app.caption)


@pytest.mark.parametrize(
    "content, done_reason, status",
    [
        ("Grounded answer [S1].", "stop", "answered"),
        ("Uncited answer.", "stop", "invalid_source_references"),
        ("Unknown citation [S99].", "stop", "invalid_source_references"),
        ("INSUFFICIENT_EVIDENCE", "stop", "model_abstained"),
        ("", "stop", "generation_error"),
        ("Partial answer [S1].", "length", "generation_error"),
    ],
)
def test_streamlit_validates_ollama_output_and_consumes_consent(
    transport, monkeypatch, ollama_enabled, content, done_reason, status
):
    connect, _, response = transport
    response.read.return_value = json.dumps({
        "done": True, "done_reason": done_reason, "message": {"content": content},
    }).encode()
    app = start_app(monkeypatch)

    app.checkbox[0].check()
    submit(app, "Unrelated question")
    assert_status(app, "abstained")
    connect.assert_not_called()

    submit(app, "Grounded question")
    assert_status(app, "generation_disabled")
    connect.assert_not_called()

    app.checkbox[0].check()
    submit(app, "Grounded question")
    assert_status(app, status)
    if done_reason == "length":
        assert all(content not in item.value for item in app.markdown)
        assert all(content not in item.value for item in app.text)
    connect.assert_called_once()
    assert app.checkbox[0].value is False

    submit(app, "Grounded question")
    assert_status(app, "generation_disabled")
    connect.assert_called_once()


@pytest.mark.parametrize("enabled, status", [(False, "generation_disabled"), (True, "uncalibrated")])
def test_streamlit_blocks_disabled_or_uncalibrated_generation(transport, monkeypatch, enabled, status):
    connect, _, _ = transport
    monkeypatch.setenv("RAG_GENERATION_PROVIDER", "ollama")
    if enabled:
        monkeypatch.setenv("RAG_ENABLE_LIVE_API", "true")
        monkeypatch.setenv("ABSTENTION_CALIBRATION_FILE", "missing-calibration.json")
    app = start_app(monkeypatch)
    assert len(app.checkbox) == 0
    submit(app, "Grounded question")
    assert_status(app, status)
    connect.assert_not_called()


@pytest.fixture
def review_workspace(tmp_path, monkeypatch):
    shutil.copytree(PROJECT_ROOT / "data", tmp_path / "data")
    calibration = tmp_path / CALIBRATION_FILE
    calibration.parent.mkdir(parents=True)
    shutil.copy2(PROJECT_ROOT / CALIBRATION_FILE, calibration)
    monkeypatch.setattr(run_one_answer_review, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(run_one_answer_review, "load_embedding_model", lambda *_: FixedEncoder())
    return tmp_path / "reports" / "answer_review_records.jsonl"


@pytest.mark.parametrize("args", [[], ["--authorize-billable-call"], [
    "--authorize-local-call", "--authorize-billable-call",
]])
def test_cli_requires_matching_consent(transport, monkeypatch, ollama_enabled, args):
    connect, _, _ = transport
    monkeypatch.setattr(sys, "argv", ["review", "--question-id", "T01", *args])
    with pytest.raises(SystemExit, match="2"):
        run_one_answer_review.main()
    connect.assert_not_called()


@pytest.mark.parametrize("change", [
    "invalid_json", "encoding", "corpus_fingerprint", "embedding_revision", "embedding_model",
    "calibration_top_k", "rrf_constant", "chunking_strategy", "test_split_used_for_calibration",
    "nonfinite", "oversized",
])
def test_review_calibration_failure_never_constructs_provider(
    change, monkeypatch, review_workspace, ollama_enabled,
):
    path = run_one_answer_review.PROJECT_ROOT / CALIBRATION_FILE
    payload = json.loads(path.read_text(encoding="utf-8"))
    if change in ("invalid_json", "encoding"):
        path.write_bytes(b"{" if change == "invalid_json" else b"\xff")
    else:
        if change in ("nonfinite", "oversized"):
            payload["retrievers"]["hybrid"]["threshold"] = (
                float("-inf") if change == "nonfinite" else 10**400
            )
        else:
            payload[change] = True if change == "test_split_used_for_calibration" else "stale"
        path.write_text(json.dumps(payload), encoding="utf-8")
    factory = Mock()
    monkeypatch.setattr(run_one_answer_review, "create_generation_provider", factory)
    monkeypatch.setattr(sys, "argv", ["review", "--question-id", "T01", "--authorize-local-call"])
    run_one_answer_review.main()
    factory.assert_not_called()
    assert json.loads(review_workspace.read_text(encoding="utf-8"))["answer_result"]["status"] == "uncalibrated"


def test_sentence_setting_rejects_fixed_calibration_and_stale_index(monkeypatch, ollama_enabled):
    app = start_app(monkeypatch)
    assert len(app.checkbox) == 1
    monkeypatch.setenv("RAG_CHUNKING_STRATEGY", "sentence")
    app.run()
    assert not app.checkbox and app.button[1].disabled
    app.button[0].click().run()
    submit(app, "Grounded question")
    assert_status(app, "uncalibrated")


def test_answer_markdown_is_inert(transport, monkeypatch, ollama_enabled):
    _, _, response = transport
    answer = "![remote](https://example.invalid/image) [S1]"
    response.read.return_value = json.dumps({
        "done": True, "done_reason": "stop", "message": {"content": answer},
    }).encode()
    app = start_app(monkeypatch)
    app.checkbox[0].check()
    submit(app, "Grounded question")
    assert any(item.value == answer for item in app.text)
    assert all(answer not in item.value for item in app.markdown)


@pytest.mark.parametrize("enabled, question_id", [(False, "T01"), (True, "C01")])
def test_cli_blocks_disabled_generation_or_validation_questions(
    transport, monkeypatch, review_workspace, ollama_enabled, enabled, question_id
):
    connect, _, _ = transport
    if not enabled:
        monkeypatch.setenv("RAG_ENABLE_LIVE_API", "false")
    monkeypatch.setattr(sys, "argv", ["review", "--question-id", question_id, "--authorize-local-call"])
    with pytest.raises(SystemExit, match="2"):
        run_one_answer_review.main()
    assert not review_workspace.exists()
    connect.assert_not_called()


@pytest.mark.parametrize("threshold, status", [(None, "uncalibrated"), (1.1, "abstained")])
def test_cli_requires_sufficient_calibrated_evidence(
    transport, monkeypatch, review_workspace, ollama_enabled, threshold, status
):
    connect, _, _ = transport
    calibration_path = run_one_answer_review.PROJECT_ROOT / CALIBRATION_FILE
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    if threshold is None:
        del calibration["retrievers"]["hybrid"]
    else:
        calibration["retrievers"]["hybrid"]["threshold"] = threshold
    calibration_path.write_text(json.dumps(calibration), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["review", "--question-id", "T01", "--authorize-local-call"])
    run_one_answer_review.main()
    assert json.loads(review_workspace.read_text(encoding="utf-8"))["answer_result"]["status"] == status
    connect.assert_not_called()


@pytest.mark.parametrize("provider_name, flag, model", [
    ("ollama", "--authorize-local-call", "qwen3:4b"),
    ("openai", "--authorize-billable-call", "configured-openai-model"),
])
def test_cli_records_the_selected_model(transport, monkeypatch, review_workspace, provider_name, flag, model):
    connect, _, _ = transport
    monkeypatch.setenv("RAG_ENABLE_LIVE_API", "true")
    openai = Mock()
    openai.model = "configured-openai-model"
    openai.generate.return_value = "Grounded answer [S1]."
    monkeypatch.setattr(OpenAIResponsesProvider, "from_settings", Mock(return_value=openai))
    if provider_name == "ollama":
        monkeypatch.setenv("RAG_GENERATION_PROVIDER", "ollama")
    monkeypatch.setattr(sys, "argv", ["review", "--question-id", "T01", flag])
    run_one_answer_review.main()

    record = json.loads(review_workspace.read_text(encoding="utf-8"))
    assert record["model_name"] == model
    assert record["answer_result"]["status"] == "answered"
    if provider_name == "ollama":
        connect.assert_called_once()
        openai.generate.assert_not_called()
    else:
        connect.assert_not_called()
        openai.generate.assert_called_once()
