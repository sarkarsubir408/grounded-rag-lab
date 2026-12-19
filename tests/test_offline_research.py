import json

import numpy as np
import pytest

from scripts.compare_support import compare, score_links
from scripts.diagnose_pilot import observe, verify_inputs


class Encoder:
    def encode(self, texts, **kwargs):
        return np.asarray([[0, 3] if text == "noise" else [2, 0] for text in texts])


def test_scores_only_cited_sources_and_normalizes():
    scores = score_links("bike", {"S1": "bicycle", "S2": "noise"}, Encoder())
    assert scores["minilm"] == {"S1": 1.0, "S2": 0.0}
    assert scores["lexical"] == {"S1": 0.0, "S2": 0.0}


def test_draft_labels_affect_metrics_only_and_partial_is_not_full():
    case = {"id": "a", "claim": "red van", "sources": {"S1": "red", "S2": "noise"},
            "draft_support": "partial", "draft_contributors": ["S1"]}
    partial = compare([case], Encoder())
    full = compare([{**case, "draft_support": "full"}], Encoder())
    for method in partial:
        assert partial[method]["rows"] == full[method]["rows"]
        assert partial[method]["claims"]["false_accept"] == 1
        assert full[method]["claims"]["agreement"] == 1
        assert partial[method]["links"]["agreement"] == 2


def test_invalid_pilot_vectors_never_scored():
    class Zero:
        def encode(self, texts, **kwargs):
            return np.zeros((len(texts), 2))

    with pytest.raises(ValueError, match="zero"):
        score_links("claim", {"S1": "text"}, Zero())
    with pytest.raises(ValueError, match="cited"):
        score_links("claim", {}, Encoder())


def test_diagnostic_fails_closed_on_replaced_manifest(tmp_path):
    (tmp_path / "bundle.sha256").write_bytes(b"")
    with pytest.raises(ValueError, match="Unexpected"):
        verify_inputs(tmp_path)


def test_diagnostic_emits_locations_without_arguments_or_paths(capsys):
    observe("unrelated", ("sensitive",))
    observe("subprocess.Popen", ("sensitive",))
    output = capsys.readouterr().out
    assert "sensitive" not in output and __file__ not in output
    record = json.loads(output)
    assert record["event"] == "subprocess.Popen"
    assert record["frames"][0][1].startswith("test_diagnostic_")
