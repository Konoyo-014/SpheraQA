#!/usr/bin/env python3
"""Unit tests for the unified 18-task deterministic SpheraQA scorer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import evaluate_spheraqa as ev


def test_choice_and_negation() -> None:
    opts = [
        {"label": "A", "text": "front-left (+45°)"},
        {"label": "B", "text": "front-right (-45°)"},
        {"label": "C", "text": "back-left (+135°)"},
        {"label": "D", "text": "back-right (-135°)"},
    ]
    item = {"options": opts, "scoring": {"mode": "choice", "value": "B"}}
    assert ev.score_single_item("B", item)["score"] == 1
    assert ev.score_single_item("<think>Not B, maybe A? Actually B.</think>The answer is B.", item)["score"] == 1
    assert ev.score_single_item("I think it is not B, it is A.", item)["score"] == 0
    assert ev.score_single_item("A or B", item)["valid"] == 0
    assert ev.score_single_item("I cannot determine the direction.", item)["valid"] == 0


def test_scalar_wraparound_and_units() -> None:
    az_item = {"scoring": {"mode": "scalar", "quantity": "azimuth_deg", "value": 175.0, "tolerance": 20.0, "circular": True}}
    assert ev.score_single_item("-175°", az_item)["score"] == 1
    assert ev.score_single_item("azimuth 170 degrees", az_item)["score"] == 1
    assert ev.score_single_item("0°", az_item)["score"] == 0

    el_item = {"scoring": {"mode": "scalar", "quantity": "elevation_deg", "value": -15.0, "tolerance": 10.0, "circular": False}}
    assert ev.score_single_item("12 degrees below", el_item)["score"] == 1

    dist_item = {"scoring": {"mode": "scalar", "quantity": "distance_m", "value": 2.0, "tolerance": 1.0, "circular": False}}
    assert ev.score_single_item("180 cm", dist_item)["score"] == 1
    assert ev.score_single_item("5.0 m", dist_item)["score"] == 0


def test_categorical_pair_nav_integer() -> None:
    mot = {"scoring": {"mode": "categorical", "allowed": ["moving", "stationary"], "value": "moving"}}
    assert ev.score_single_item("still moving", mot)["score"] == 1
    assert ev.score_single_item("not stationary", mot)["score"] == 1
    assert ev.score_single_item("did not move", mot)["score"] == 0

    pair = {"sub_metric": "pairwise_distance", "scoring": {"mode": "pair_choice", "source_pair": ["dog", "bell"], "value": "second"}}
    assert ev.score_single_item("the bell is closer than the dog", pair)["score"] == 1
    assert ev.score_single_item("the dog is closer", pair)["score"] == 0

    nav = {"scoring": {"mode": "navigation", "value": "left"}}
    assert ev.score_single_item("Turn left 90°.", nav)["score"] == 1
    assert ev.score_single_item("Already facing it.", nav)["score"] == 0

    cnt = {"scoring": {"mode": "integer", "value": 3}}
    assert ev.score_single_item("Three distinct sources.", cnt)["score"] == 1
    assert ev.score_single_item("2", cnt)["score"] == 0


def test_json_coords_trajectory_and_wer() -> None:
    jc = {
        "scoring": {
            "mode": "json_coords",
            "value": {"azimuth_deg": 45.0, "elevation_deg": 0.0, "distance_m": 2.0},
            "tolerances": {"azimuth_deg": 20.0, "elevation_deg": 10.0, "distance_m": 1.0},
        }
    }
    assert ev.score_single_item('{"azimuth_deg": 50, "elevation_deg": 3, "distance_m": 2.3}', jc)["score"] == 1
    assert ev.score_single_item('{"azimuth_deg": 50, "elevation_deg": 3, "distance_m": 5.0}', jc)["score"] == 0

    tr = {
        "scoring": {
            "mode": "trajectory",
            "value": {
                "type": "dynamic",
                "required_points": [
                    {"time_s": 0.0, "azimuth_deg": 0.0, "elevation_deg": 0.0, "distance_m": 2.0},
                    {"time_s": 1.0, "azimuth_deg": 30.0, "elevation_deg": 0.0, "distance_m": 2.0},
                ],
            },
            "tolerances": {"azimuth_deg": 20.0, "elevation_deg": 10.0, "distance_m": 1.0},
        }
    }
    pred_ok = json.dumps({
        "type": "dynamic",
        "trajectory": [
            {"time_s": 0.0, "azimuth_deg": 5.0, "elevation_deg": 0.0, "distance_m": 2.0},
            {"time_s": 1.0, "azimuth_deg": 35.0, "elevation_deg": 0.0, "distance_m": 2.2},
        ],
    })
    assert ev.score_single_item(pred_ok, tr)["score"] == 1
    pred_static = json.dumps({
        "type": "static",
        "trajectory": [{"azimuth_deg": 5.0, "elevation_deg": 0.0, "distance_m": 2.0}],
    })
    assert ev.score_single_item(pred_static, tr)["score"] == 0

    asr = {
        "scoring": {
            "mode": "wer_threshold",
            "reference_text": "twenty four birds sang outside",
            "competing_text": "the bus arrived late yesterday",
            "max_wer": 0.35,
        }
    }
    assert ev.score_single_item("24 birds sang outside", asr)["score"] == 1
    assert ev.score_single_item("the bus arrived late yesterday", asr)["score"] == 0


def test_gold_self_check_if_dataset_present() -> None:
    ds_path = ROOT / "spheraqa.jsonl"
    if not ds_path.is_file():
        return
    checked = 0
    for line in ds_path.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        it = json.loads(line)
        sc = it["scoring"]
        mode = sc["mode"]
        if mode == "choice":
            pred = sc["value"]
        elif mode == "categorical":
            pred = sc["value"]
        elif mode == "pair_choice":
            pred = sc["value"]
        elif mode == "navigation":
            pred = sc["value"]
        elif mode == "integer":
            pred = str(sc["value"])
        elif mode == "scalar":
            pred = str(sc["value"])
        elif mode == "json_coords":
            pred = json.dumps(sc["value"])
        elif mode == "trajectory":
            pts = sc["value"]["points"] if sc["value"]["type"] == "static" else sc["value"]["required_points"]
            pred = json.dumps({"type": sc["value"]["type"], "trajectory": pts})
        elif mode == "wer_threshold":
            pred = sc["reference_text"]
        else:
            raise AssertionError(f"Unknown mode: {mode}")
        res = ev.score_single_item(pred, it)
        assert res["score"] == 1, f"Gold self-check failed on {it['id']} ({mode}): {res}"
        checked += 1
    assert checked == 14600, f"Expected 14600 gold checks, got {checked}"


if __name__ == "__main__":
    test_choice_and_negation()
    test_scalar_wraparound_and_units()
    test_categorical_pair_nav_integer()
    test_json_coords_trajectory_and_wer()
    test_gold_self_check_if_dataset_present()
    print("ALL SCORER TESTS PASSED")
