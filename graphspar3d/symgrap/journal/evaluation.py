"""SymGrap `C0`–`C4` evaluation metrics: overall/spatial/occlusion/multi-hop QA accuracy,
calibration (`ECE`, `Brier`), abstention selective accuracy & AURC, and reasoning consistency.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from graphspar3d.musep.uncertainty.evaluation_plots import compute_binary_calibration_metrics


def classify_question_categories(question: str, program: Optional[List[dict]] = None) -> Dict[str, bool]:
    q = question.lower()
    fn_names = [str(s.get("function", "")).lower() for s in (program or [])]
    relate_hops = sum(1 for fn in fn_names if fn == "relate" or fn.startswith("relate_"))
    if relate_hops == 0:
        relate_hops = sum(q.count(tok) for tok in ("left of", "right of", "behind", "in front of", "occlud"))

    is_occ = any("occlud" in fn or "visibility" in fn for fn in fn_names) or any(
        tok in q for tok in ("occlud", "hidden", "blocked", "partially visible", "obscured")
    )
    is_spatial = relate_hops >= 1 or any(
        tok in q for tok in ("left", "right", "behind", "front", "closest", "nearest", "farther")
    )
    return {
        "is_spatial": is_spatial,
        "is_occlusion": is_occ,
        "is_multihop": relate_hops >= 2 or len(fn_names) >= 6,
    }


def normalize_vqa_answer(ans: Any) -> str:
    s = str(ans if ans is not None else "").strip().lower()
    if s == "grey":
        return "gray"
    if s in ("true", "1") and s not in ("1",):
        return "yes"
    return s


def evaluate_symgrap_predictions(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate SymGrap QA metrics over `records`, each containing:
    `question`, `gt_answer`, `gt_answers_all`, `pred_answer`, `best_candidate_answer`,
    `abstained`, `confidence`, `program`, `scene_id`.
    """
    if not records:
        return {"evaluated_questions": 0}

    overall_forced_hits: List[int] = []
    overall_emitted_hits: List[int] = []
    selective_hits: List[int] = []
    spatial_hits: List[int] = []
    occlusion_hits: List[int] = []
    multihop_hits: List[int] = []
    confs: List[float] = []

    abstained_count = 0
    by_scene_answers: Dict[str, List[int]] = {}

    for rec in records:
        valid_gts = {normalize_vqa_answer(a) for a in (rec.get("gt_answers_all") or [rec.get("gt_answer")]) if a is not None}
        cand_ans = normalize_vqa_answer(rec.get("best_candidate_answer", rec.get("pred_answer")))
        emit_ans = normalize_vqa_answer(rec.get("pred_answer"))
        abstained = bool(rec.get("abstained", False))
        conf = float(rec.get("confidence", 0.5))

        cand_ok = int(cand_ans in valid_gts)
        emit_ok = 0 if abstained else int(emit_ans in valid_gts)

        overall_forced_hits.append(cand_ok)
        overall_emitted_hits.append(emit_ok)
        confs.append(conf)

        if abstained:
            abstained_count += 1
        else:
            selective_hits.append(emit_ok)

        cats = classify_question_categories(str(rec.get("question", "")), rec.get("program"))
        if cats["is_spatial"]:
            spatial_hits.append(cand_ok)
        if cats["is_occlusion"]:
            occlusion_hits.append(cand_ok)
        if cats["is_multihop"]:
            multihop_hits.append(cand_ok)

        sid = str(rec.get("scene_id") or rec.get("image_id") or "")
        if sid:
            by_scene_answers.setdefault(sid, []).append(cand_ok)

    n = len(records)
    coverage = (n - abstained_count) / float(n)
    cal = compute_binary_calibration_metrics(confs, overall_forced_hits)

    # Scene-level reasoning consistency: fraction of multi-question scenes where all questions are answered consistently/correctly.
    multi_q_scenes = [hits for hits in by_scene_answers.values() if len(hits) >= 2]
    consistency = (
        sum(1 for hits in multi_q_scenes if all(h == 1 for h in hits)) / float(len(multi_q_scenes))
        if multi_q_scenes
        else None
    )

    return {
        "evaluated_questions": n,
        "accuracy": {
            "overall_qa_accuracy": round(sum(overall_forced_hits) / float(n), 4),
            "emitted_strict_accuracy": round(sum(overall_emitted_hits) / float(n), 4),
            "spatial_qa_accuracy": round(sum(spatial_hits) / float(len(spatial_hits)), 4) if spatial_hits else None,
            "occlusion_qa_accuracy": round(sum(occlusion_hits) / float(len(occlusion_hits)), 4) if occlusion_hits else None,
            "multihop_qa_accuracy": round(sum(multihop_hits) / float(len(multihop_hits)), 4) if multihop_hits else None,
        },
        "abstention_and_selective_prediction": {
            "abstention_rate": round(abstained_count / float(n), 4),
            "coverage": round(coverage, 4),
            "selective_accuracy_on_answered": round(sum(selective_hits) / float(len(selective_hits)), 4)
            if selective_hits
            else None,
            "aurc": cal["aurc"],
        },
        "confidence_calibration": {
            "ece": cal["ece"],
            "brier_score": cal["brier_score"],
            "nll": cal["nll"],
            "accuracy_at_thresholds": cal["accuracy_at_thresholds"],
        },
        "reasoning_consistency": {
            "all_correct_multi_question_scene_rate": round(consistency, 4) if consistency is not None else None,
            "num_multi_question_scenes": len(multi_q_scenes),
        },
    }
