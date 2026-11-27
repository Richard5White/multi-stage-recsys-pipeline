from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_funnel_never_injects_ground_truth():
    source = (ROOT / "scripts" / "06_eval_funnel.py").read_text(encoding="utf-8")
    assert "candidate_ground_truth_injections\": 0" in source
    assert "cand_list[i] = cand_list[i][:-1] + [g]" not in source


def test_final_requires_frozen_protocol():
    source = (ROOT / "scripts" / "04_eval_recall.py").read_text(encoding="utf-8")
    assert "Frozen validation config is required for final mode" in source
    assert "select must use valid; final must use test" in source


def test_score_blend_is_validation_frozen():
    source = (ROOT / "scripts" / "06_eval_funnel.py").read_text(encoding="utf-8")
    assert 'frozen["score_blend_alpha"] = selected_alpha' in source
    assert 'selected_alpha = float(frozen["score_blend_alpha"])' in source
    assert 'required = {"ranker_model", "score_blend_alpha", "mmr_lambda"}' in source
