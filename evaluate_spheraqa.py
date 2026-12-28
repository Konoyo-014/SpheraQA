#!/usr/bin/env python3
"""Deterministic scorer for the unified 3-level x 18-task SpheraQA benchmark."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

CANONICAL_TASKS: dict[str, list[str]] = {
    "L1": [
        "l1_continuous_doa_distance",
        "l1_polar_coords_and_trajectory",
        "l1_directional_hemifield",
        "l1_source_count_and_acoustics",
        "l1_motion_state",
        "l1_motion_direction_3d",
    ],
    "L2": [
        "l2_location_given_identity",
        "l2_identity_given_location",
        "l2_target_speech_transcription",
        "l2_pairwise_distance_and_elevation",
        "l2_relative_direction_and_navigation",
        "l2_spatiotemporal_order_and_interval",
    ],
    "L3": [
        "l3_controlled_yaw_and_bearing",
        "l3_causal_height_and_equal_w",
        "l3_counterfactual_listener_rotation",
        "l3_counterfactual_source_intervention",
        "l3_multihop_spatiotemporal_reasoning",
        "l3_physical_consistency_and_abduction",
    ],
}
TASK_TO_LEVEL = {t: lvl for lvl, ts in CANONICAL_TASKS.items() for t in ts}

SIGNED_NUM_RE = re.compile(r"(?<!\d)[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
WORD_RE = re.compile(r"[a-z0-9']+")
REFUSAL_RE = re.compile(
    r"don't\s+know|do\s+not\s+know|cannot\s+determine|cannot\s+tell|can't\s+tell"
    r"|unable\s+to\s+determine|\buncertain\b|\bunknown\b|insufficient\s+information",
    re.I,
)

WORD_NUMS = {
    "zero": 0, "one": 1, "single": 1, "two": 2, "pair": 2,
    "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
}

SPOKEN_NUM_MAP = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
}


def is_real_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def normalize_minus(s: str) -> str:
    return s.replace("−", "-").replace("–", "-").replace("—", "-").replace("－", "-")


def normalize_asr_words(s: str) -> list[str]:
    clean = s.lower().replace("’", "'").replace("‘", "'").replace("-", " ")
    raw_tokens = WORD_RE.findall(clean)
    tens_map = {
        "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
        "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    }
    ones_map = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9,
    }
    out: list[str] = []
    i = 0
    while i < len(raw_tokens):
        tok = raw_tokens[i]
        if tok in tens_map and i + 1 < len(raw_tokens) and raw_tokens[i + 1] in ones_map:
            out.append(str(tens_map[tok] + ones_map[raw_tokens[i + 1]]))
            i += 2
            continue
        out.append(SPOKEN_NUM_MAP.get(tok, tok))
        i += 1
    return out


def strip_think(raw: str) -> str:
    t = (raw or "").strip()
    if re.search(r"</\s*think\s*>", t, flags=re.I):
        t = re.split(r"\|?<\s*/\s*think\s*>\|?", t, flags=re.I)[-1].strip()
    elif re.search(r"<\s*think\s*>", t, flags=re.I):
        return ""
    ans_blocks = re.findall(r"\|?<\s*answer\s*>\|?\s*(.*?)\s*\|?<\s*/\s*answer\s*>\|?", t, flags=re.S | re.I)
    if ans_blocks:
        t = ans_blocks[-1].strip()
    markers = list(re.finditer(r"(?:^|\n)\s*(?:final\s+answer|answer)\s*[:：]\s*", t, flags=re.I))
    if markers:
        t = t[markers[-1].end():].strip()
    if t.startswith("```") and t.endswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.I).removesuffix("```").strip()
    return t.replace("**", "").strip()


def wrap_err_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def polar_to_xyz(az_deg: float, el_deg: float, dist_m: float) -> tuple[float, float, float]:
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    return (
        dist_m * math.cos(el) * math.cos(az),
        dist_m * math.cos(el) * math.sin(az),
        dist_m * math.sin(el),
    )


def word_error_rate(ref: str, hyp: str) -> float:
    r_words = normalize_asr_words(ref)
    h_words = normalize_asr_words(hyp)
    if not r_words:
        return 0.0 if not h_words else 1.0
    n, m = len(r_words), len(h_words)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if r_words[i - 1] == h_words[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m] / n


def _is_negated_opt(s: str, letter: str) -> bool:
    pat1 = rf"\b(?:not|isn't|wrong|incorrect|reject|exclude|eliminate)\s*(?:option|choice)?\s*[\(\[]?\s*{letter}(?![A-Za-z])"
    pat2 = rf"\b(?:option|choice)?\s*[\(\[]?\s*{letter}(?![A-Za-z])\s*(?:is\s+wrong|is\s+incorrect|is\s+false|is\s+eliminated)"
    return bool(re.search(pat1, s, re.I) or re.search(pat2, s, re.I))


def parse_choice(text: str, options: list[dict] | None = None) -> str | None:
    if not text or REFUSAL_RE.search(text):
        return None
    opt_labels = {str(o["label"]).upper() for o in (options or []) if isinstance(o, dict) and o.get("label")}
    valid_labels = opt_labels if opt_labels else {"A", "B", "C", "D"}
    s = text.strip()
    if re.fullmatch(r"[\(\[（]?\s*([A-Za-z])\s*[\)\]）.。!]*", s):
        cand = re.search(r"([A-Za-z])", s).group(1).upper()
        return cand if cand in valid_labels else None

    if re.search(r"(?<![A-Za-z])[A-D]\s*(?:\bor\b|\band\b|/)\s*[A-D](?![A-Za-z])", s):
        return None

    m = re.match(r"^\s*[\(\[（]?\s*([A-D])\s*[\)\]）.、:：]", s)
    if m and m.group(1).upper() in valid_labels and not _is_negated_opt(s, m.group(1).upper()):
        return m.group(1).upper()

    exp_hits = []
    for m2 in re.finditer(
        r"\b(?:option|choice|answer|select|final answer)\s*(?:is|:)?\s*(?:[\(\[]\s*([A-Da-d])\s*[\)\]]|([A-D])(?![A-Za-z]))",
        s,
        re.I,
    ):
        tok = m2.group(1) or m2.group(2)
        if m2.group(1) is not None or tok.isupper():
            cand = tok.upper()
            if cand in valid_labels and not _is_negated_opt(s, cand):
                exp_hits.append(cand)
    if exp_hits:
        return exp_hits[-1]

    if options:
        low_s = " ".join(s.lower().split())
        matched_lbls = [
            str(o["label"]).upper()
            for o in options
            if o.get("text")
            and str(o["label"]).upper() in valid_labels
            and " ".join(str(o["text"]).lower().split()).rstrip(".") in low_s
            and not _is_negated_opt(s, str(o["label"]).upper())
        ]
        if len(set(matched_lbls)) == 1:
            return matched_lbls[0]

    cands = [
        c for c in re.findall(r"(?<![A-Za-z])([A-D])(?=\s*[\)\].,:;!]|$)", s)
        if c in valid_labels and not _is_negated_opt(s, c)
    ]
    if len(set(cands)) == 1:
        return cands[0]
    return None


def parse_scalar(text: str, quantity: str) -> float | None:
    if not text or REFUSAL_RE.search(text):
        return None
    norm = normalize_minus(text).strip()
    if re.search(r"\b(?:reject|exclude|not|isn't|is\s+not)\s+[-+]?\d", norm, re.I):
        return None

    key_map = {
        "azimuth_deg": ("azimuth_deg", "azimuth", "bearing_deg", "yaw_deg", "value"),
        "elevation_deg": ("elevation_deg", "elevation", "value"),
        "distance_m": ("distance_m", "distance", "range_m", "value"),
    }
    allowed_keys = key_map.get(quantity, (quantity, "value"))

    if norm.startswith("{"):
        s_i, e_i = norm.find("{"), norm.rfind("}")
        if s_i >= 0 and e_i > s_i:
            try:
                obj = json.loads(norm[s_i : e_i + 1])
                if isinstance(obj, dict):
                    for k in allowed_keys:
                        if k in obj and is_real_number(obj[k]):
                            return float(obj[k])
                    return None
            except json.JSONDecodeError:
                return None

    s = re.split(r"±|\+/-", norm)[0].strip()
    if re.fullmatch(r"\s*\d+(?:\.\d+)?\s*[-~～]\s*\d+(?:\.\d+)?\s*[a-zA-Z°/]*\s*", s):
        return None

    def _apply_scalar_suffix(v: float, suffix_str: str, full_text: str) -> float:
        low_sf = suffix_str.lower()
        if quantity == "distance_m":
            if re.match(r"^\s*(?:cm|centimeters?|centimetres?)\b", low_sf):
                return v * 0.01
        elif quantity == "azimuth_deg" and v > 0:
            if re.match(r"^\s*(?:°|degrees?|deg)?\s*(?:to the right|right\b|clockwise\b)", low_sf):
                return -v
            if re.search(r"\b(?:right|clockwise)\b", full_text, re.I) and not re.search(r"\bleft\b", full_text, re.I):
                return -v
        elif quantity == "elevation_deg" and v > 0:
            if re.match(r"^\s*(?:°|degrees?|deg)?\s*(?:below\b|downward\b|under\b)", low_sf):
                return -v
            if re.search(r"\b(?:below|downward)\b", full_text, re.I) and not re.search(r"\babove\b", full_text, re.I):
                return -v
        return v

    num_tok = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    label_pat = {
        "azimuth_deg": rf"\b(?:azimuth|yaw|bearing)\b[^-\d+]{{0,16}}{num_tok}",
        "elevation_deg": rf"\b(?:elevation|pitch)\b[^-\d+]{{0,16}}{num_tok}",
        "distance_m": rf"\b(?:distance|range)\b[^-\d+]{{0,16}}{num_tok}",
    }.get(quantity)
    if label_pat:
        m_lbl = re.search(label_pat, s, re.I)
        if m_lbl:
            val_lbl = float(m_lbl.group(1))
            if math.isfinite(val_lbl):
                return _apply_scalar_suffix(val_lbl, s[m_lbl.end() : m_lbl.end() + 28], s)

    matches = list(SIGNED_NUM_RE.finditer(s))
    if not matches:
        return None
    last_m = matches[-1]
    val = float(last_m.group(0))
    if not math.isfinite(val):
        return None
    return _apply_scalar_suffix(val, s[last_m.end() : last_m.end() + 28], s)


def parse_categorical(text: str, allowed: list[str]) -> str | None:
    if not text or REFUSAL_RE.search(text):
        return None
    low = text.lower().strip(" .!?,;:\"'")
    if not low:
        return None
    if low in allowed:
        return low

    if set(allowed) == {"stationary", "moving"}:
        if re.search(r"\bstill\s+(?:mov(?:ing|es|ed)|travel(?:ing|s)|walk(?:ing|s)|shift(?:ing|s))\b", low):
            return "moving"
        if re.search(r"\bnot\s+(?:stationary|static|fixed)\b", low):
            return "moving"
        if re.search(r"\b(?:not|never)\s+mov(?:ing|e|ed)\b|\bdid\s+not\s+move\b|\bno\s+motion\b", low):
            return "stationary"

    syn_map = {
        "stationary": [r"\bstationary\b", r"\bstatic\b", r"\bstill\b(?!\s+mov)", r"\bfixed\s+position\b"],
        "moving": [r"\bmoving\b", r"\bdynamic\b", r"\bin\s+motion\b", r"\bmoves\b", r"\bmoved\b"],
        "left": [r"\bleft\b", r"\bleftward\b"],
        "right": [r"\bright\b", r"\brightward\b"],
        "front": [r"\bfront\b", r"\bahead\b", r"\bforward\b"],
        "back": [r"(?<!-)\bback\b(?!-)", r"\bbehind\b", r"\brear\b"],
        "up": [r"\bup\b", r"\babove\b", r"\bupper\b", r"\bhigher\b"],
        "down": [r"\bdown\b", r"\bbelow\b", r"\blower\b"],
        "near": [r"\bnear\b", r"\bclose\b"],
        "far": [r"\bfar\b", r"\bdistant\b"],
    }
    hits = []
    for lbl in allowed:
        for pat in syn_map.get(lbl, [rf"\b{re.escape(lbl)}\b"]):
            for m in re.finditer(pat, low):
                prefix = low[max(0, m.start() - 12) : m.start()]
                if re.search(r"\b(?:not|never|neither|nor|isn't)\s+$", prefix):
                    continue
                hits.append(lbl)
                break
            if lbl in hits:
                break
    if len(set(hits)) == 1:
        return hits[0]
    return None


def parse_pair_choice(text: str, source_pair: list[str], sub_metric: str = "") -> str | None:
    if not text or REFUSAL_RE.search(text):
        return None
    low = text.lower().strip(" .!?,;:\"'")
    if not low:
        return None
    if low in ("first", "the first", "first source", "former"):
        return "first"
    if low in ("second", "the second", "second source", "latter"):
        return "second"

    s0, s1 = source_pair[0].lower(), source_pair[1].lower()
    neg0 = bool(re.search(rf"\b(?:not|neither|isn't)\s+(?:the\s+)?{re.escape(s0)}\b", low))
    neg1 = bool(re.search(rf"\b(?:not|neither|isn't)\s+(?:the\s+)?{re.escape(s1)}\b", low))
    in0 = (s0 in low) and not neg0
    in1 = (s1 in low) and not neg1
    if in0 and not in1 and not neg1:
        return "first"
    if in1 and not in0 and not neg0:
        return "second"

    if (s0 in low) and (s1 in low):
        if sub_metric == "pairwise_elevation":
            pos_rel = r"(?:higher|positioned\s+higher|above|greater\s+elevation)"
            neg_rel = r"(?:lower|positioned\s+lower|below|smaller\s+elevation)"
        else:
            pos_rel = r"(?:closer|nearer|shorter\s+distance|smaller\s+distance)"
            neg_rel = r"(?:farther|further|more\s+distant|greater\s+distance)"
        m_pos = re.search(rf"({re.escape(s0)}|{re.escape(s1)})\s+(?:is\s+|lies\s+|sits\s+)?{pos_rel}", low)
        if m_pos:
            return "first" if m_pos.group(1) == s0 else "second"
        m_neg = re.search(rf"({re.escape(s0)}|{re.escape(s1)})\s+(?:is\s+|lies\s+|sits\s+)?{neg_rel}", low)
        if m_neg:
            return "second" if m_neg.group(1) == s0 else "first"

    has_f = bool(re.search(r"\bfirst\b", low)) and not bool(re.search(r"\bnot\s+(?:the\s+)?first\b", low))
    has_s = bool(re.search(r"\bsecond\b", low)) and not bool(re.search(r"\bnot\s+(?:the\s+)?second\b", low))
    if has_f and not has_s:
        return "first"
    if has_s and not has_f:
        return "second"
    return None


def parse_navigation(text: str) -> str | None:
    if not text or REFUSAL_RE.search(text):
        return None
    low = normalize_minus(text).lower().strip(" .!?,;:\"'")
    if not low:
        return None
    if low in ("front", "left", "right", "back"):
        return low

    turn_l = bool(re.search(r"(?:turn|rotate|yaw)\s+(?:to\s+the\s+)?left\b|\bcounterclockwise\b|\banticlockwise\b", low))
    turn_r = bool(re.search(r"(?:turn|rotate|yaw)\s+(?:to\s+the\s+)?right\b|(?<!counter)\bclockwise\b", low))
    turn_b = bool(re.search(r"turn\s+around|turn\s+back|(?<!\d)180(?:\.0+)?\s*(?:°|deg|degrees?)\b", low))
    no_turn = bool(re.search(r"already\s+facing|no\s+turn|do\s+not\s+turn|stay\s+facing|(?<![\d.])0(?:\.0+)?\s*(?:°|deg|degrees?)\b", low))

    if sum([turn_l, turn_r, turn_b, no_turn]) == 1:
        if turn_l:
            return "left"
        if turn_r:
            return "right"
        if turn_b:
            return "back"
        return "front"

    has_l = bool(re.search(r"(?<!-)\bleft\b(?!-)", low))
    has_r = bool(re.search(r"(?<!-)\bright\b(?!-)", low))
    has_f = bool(re.search(r"(?<!-)\bfront\b(?!-)|\bstraight\s+ahead\b", low))
    has_b = bool(re.search(r"(?<!-)\bback\b(?!-)|\bbehind\b", low))
    if sum([has_l, has_r, has_f, has_b]) == 1:
        return "left" if has_l else ("right" if has_r else ("front" if has_f else "back"))
    return None


def parse_integer(text: str) -> int | None:
    if not text or REFUSAL_RE.search(text):
        return None
    low = normalize_minus(text).lower().strip(" .!?,;:\"'")
    if not low or re.search(r"-\s*\d+", low):
        return None
    if re.fullmatch(r"\d+", low):
        return int(low)
    if low in WORD_NUMS:
        return WORD_NUMS[low]
    for w, n in WORD_NUMS.items():
        if re.search(rf"\b{w}\b\s+(?:distinct\s+|active\s+|sound\s+)*sources?", low):
            return n
    nums = re.findall(r"(?<![-\d])(\d+)\b", low)
    if len(nums) == 1:
        return int(nums[0])
    return None


def parse_json_coords(text: str) -> dict | None:
    if not text or REFUSAL_RE.search(text):
        return None
    norm = normalize_minus(text)
    s_i, e_i = norm.find("{"), norm.rfind("}")
    if s_i >= 0 and e_i > s_i:
        try:
            obj = json.loads(norm[s_i : e_i + 1])
            if isinstance(obj, dict):
                az = obj.get("azimuth_deg", obj.get("azimuth"))
                el = obj.get("elevation_deg", obj.get("elevation"))
                di = obj.get("distance_m", obj.get("distance"))
                if all(is_real_number(v) for v in (az, el, di)):
                    if 0.0 <= float(di) <= 1000.0 and -90.0 <= float(el) <= 90.0:
                        return {"azimuth_deg": float(az), "elevation_deg": float(el), "distance_m": float(di)}
                return None
        except json.JSONDecodeError:
            return None

    m_az = re.search(r"\bazimuth\b[^-\d+]{0,16}([-+]?\d+(?:\.\d+)?)", norm, re.I)
    m_el = re.search(r"\belevation\b[^-\d+]{0,16}([-+]?\d+(?:\.\d+)?)", norm, re.I)
    m_di = re.search(r"\bdistance\b[^-\d+]{0,16}([-+]?\d+(?:\.\d+)?)", norm, re.I)
    if m_az and m_el and m_di:
        az, el, di = float(m_az.group(1)), float(m_el.group(1)), float(m_di.group(1))
        if all(math.isfinite(v) for v in (az, el, di)) and 0.0 <= di <= 1000.0 and -90.0 <= el <= 90.0:
            return {"azimuth_deg": az, "elevation_deg": el, "distance_m": di}
    return None


def score_trajectory(text: str, ref_val: dict, tols: dict) -> dict:
    if not text or REFUSAL_RE.search(text):
        return {"score": 0, "valid": 0}
    norm = normalize_minus(text)
    s_i, e_i = norm.find("{"), norm.rfind("}")
    if s_i < 0 or e_i <= s_i:
        return {"score": 0, "valid": 0}
    try:
        obj = json.loads(norm[s_i : e_i + 1])
    except json.JSONDecodeError:
        return {"score": 0, "valid": 0}
    if not isinstance(obj, dict):
        return {"score": 0, "valid": 0}

    pts_raw = obj.get("trajectory", obj.get("points", obj.get("positions")))
    if pts_raw is None and isinstance(obj.get("position"), dict):
        pts_raw = [obj["position"]]
    if not isinstance(pts_raw, list) or not pts_raw:
        return {"score": 0, "valid": 0}

    raw_kind = str(obj.get("type", "")).strip().lower()
    if raw_kind in ("stationary", "static"):
        kind = "static"
    elif raw_kind in ("dynamic", "moving"):
        kind = "dynamic"
    elif not raw_kind and len(pts_raw) == 1 and isinstance(pts_raw[0], dict) and "time_s" not in pts_raw[0]:
        kind = "static"
    elif not raw_kind and len(pts_raw) >= 2:
        kind = "dynamic"
    else:
        return {"score": 0, "valid": 0}

    pts = []
    for p in pts_raw:
        if not isinstance(p, dict):
            return {"score": 0, "valid": 0}
        az = p.get("azimuth_deg", p.get("azimuth"))
        el = p.get("elevation_deg", p.get("elevation"))
        di = p.get("distance_m", p.get("distance"))
        tm = p.get("time_s", p.get("time", p.get("timestamp_s", p.get("t"))))
        if not all(is_real_number(v) for v in (az, el, di)):
            return {"score": 0, "valid": 0}
        if not (0.0 <= float(di) <= 1000.0) or not (-90.0 <= float(el) <= 90.0):
            return {"score": 0, "valid": 0}
        entry = {"azimuth_deg": float(az), "elevation_deg": float(el), "distance_m": float(di)}
        if tm is not None:
            if not is_real_number(tm) or float(tm) < 0.0:
                return {"score": 0, "valid": 0}
            entry["time_s"] = float(tm)
        pts.append(entry)

    req = ref_val.get("required_points") or ref_val.get("points") or []
    if not req:
        raise ValueError("Empty trajectory reference points")

    ref_type = str(ref_val["type"]).lower()
    if kind != ref_type:
        return {"score": 0, "valid": 1, "point_fraction": 0.0}

    if kind == "static":
        if len(pts) != 1:
            return {"score": 0, "valid": 1, "point_fraction": 0.0}
        pp, rp = pts[0], req[0]
        ok_pt = (
            wrap_err_deg(pp["azimuth_deg"], float(rp["azimuth_deg"])) <= tols["azimuth_deg"]
            and abs(pp["elevation_deg"] - float(rp["elevation_deg"])) <= tols["elevation_deg"]
            and abs(pp["distance_m"] - float(rp["distance_m"])) <= tols["distance_m"]
        )
        return {"score": int(ok_pt), "valid": 1, "point_fraction": float(int(ok_pt))}

    if any("time_s" not in p for p in pts):
        return {"score": 0, "valid": 0}
    if any(pts[k + 1]["time_s"] <= pts[k]["time_s"] for k in range(len(pts) - 1)):
        return {"score": 0, "valid": 0}

    hits = []
    used_t: set[int] = set()
    for rp in req:
        rt = float(rp.get("time_s", 0.0))
        cands = [
            (abs(p["time_s"] - rt), idx, p)
            for idx, p in enumerate(pts)
            if idx not in used_t and abs(p["time_s"] - rt) <= 0.06
        ]
        if not cands:
            hits.append(False)
            continue
        cands.sort(key=lambda x: x[0])
        _, best_idx, pp = cands[0]
        used_t.add(best_idx)
        ok_pt = (
            wrap_err_deg(pp["azimuth_deg"], float(rp["azimuth_deg"])) <= tols["azimuth_deg"]
            and abs(pp["elevation_deg"] - float(rp["elevation_deg"])) <= tols["elevation_deg"]
            and abs(pp["distance_m"] - float(rp["distance_m"])) <= tols["distance_m"]
        )
        hits.append(ok_pt)
    return {"score": int(all(hits)), "valid": 1, "point_fraction": round(sum(hits) / len(hits), 4)}


def score_single_item(raw_pred: str, item: dict) -> dict:
    t = strip_think(raw_pred)
    sc = item["scoring"]
    mode = sc["mode"]

    if mode == "choice":
        p = parse_choice(t, item.get("options"))
        return {"score": int(p == sc["value"]), "valid": int(p is not None), "parsed": p}

    if mode == "categorical":
        p = parse_categorical(t, sc["allowed"])
        return {"score": int(p == sc["value"]), "valid": int(p is not None), "parsed": p}

    if mode == "pair_choice":
        p = parse_pair_choice(t, sc["source_pair"], item.get("sub_metric", ""))
        return {"score": int(p == sc["value"]), "valid": int(p is not None), "parsed": p}

    if mode == "navigation":
        p = parse_navigation(t)
        return {"score": int(p == sc["value"]), "valid": int(p is not None), "parsed": p}

    if mode == "integer":
        p = parse_integer(t)
        return {"score": int(p == int(sc["value"])), "valid": int(p is not None), "parsed": p}

    if mode == "scalar":
        p = parse_scalar(t, sc["quantity"])
        if p is None or not math.isfinite(p):
            return {"score": 0, "valid": 0, "parsed": None, "error": None}
        if sc["quantity"] == "distance_m" and not (0.0 <= p <= 1000.0):
            return {"score": 0, "valid": 0, "parsed": None, "error": None}
        if sc["quantity"] == "elevation_deg" and not (-90.0 <= p <= 90.0):
            return {"score": 0, "valid": 0, "parsed": None, "error": None}
        g = float(sc["value"])
        err = wrap_err_deg(p, g) if sc.get("circular") else abs(p - g)
        return {
            "score": int(err <= float(sc["tolerance"]) + 1e-9),
            "valid": 1,
            "parsed": round(p, 3),
            "error": round(err, 4),
        }

    if mode == "json_coords":
        p = parse_json_coords(t)
        if p is None:
            return {"score": 0, "valid": 0, "parsed": None}
        ref = sc["value"]
        tols = sc["tolerances"]
        e_az = wrap_err_deg(p["azimuth_deg"], float(ref["azimuth_deg"]))
        e_el = abs(p["elevation_deg"] - float(ref["elevation_deg"]))
        e_di = abs(p["distance_m"] - float(ref["distance_m"]))
        xyz_p = polar_to_xyz(p["azimuth_deg"], p["elevation_deg"], p["distance_m"])
        xyz_r = polar_to_xyz(float(ref["azimuth_deg"]), float(ref["elevation_deg"]), float(ref["distance_m"]))
        err_3d = math.dist(xyz_p, xyz_r)
        ok = int(e_az <= tols["azimuth_deg"] and e_el <= tols["elevation_deg"] and e_di <= tols["distance_m"])
        return {
            "score": ok,
            "valid": 1,
            "parsed": p,
            "errors": {"az": round(e_az, 3), "el": round(e_el, 3), "dist": round(e_di, 3), "e3d_m": round(err_3d, 4)},
        }

    if mode == "trajectory":
        return score_trajectory(t, sc["value"], sc["tolerances"])

    if mode == "wer_threshold":
        if not t or REFUSAL_RE.search(t):
            return {"score": 0, "valid": 0, "wer": 1.0}
        ref_words = normalize_asr_words(sc["reference_text"])
        hyp_words = normalize_asr_words(t)
        if not hyp_words:
            return {"score": 0, "valid": 0, "wer": 1.0}
        wer = word_error_rate(sc["reference_text"], t)
        max_len = max(len(ref_words) + 5, int(math.ceil(1.45 * len(ref_words))))
        len_ok = len(hyp_words) <= max_len
        comp_txt = sc.get("competing_text") or ""
        comp_wer = word_error_rate(comp_txt, t) if comp_txt else 1.0
        sel_ok = (not comp_txt) or (wer + 0.10 < comp_wer)
        ok = int(wer <= float(sc["max_wer"]) + 1e-9 and len_ok and sel_ok)
        return {"score": ok, "valid": 1, "wer": round(wer, 4), "competing_wer": round(comp_wer, 4)}

    raise ValueError(f"Unsupported scoring mode: {mode}")


def binary_macro_f1(pairs: list[tuple[str, str | None]], pos_label: str, neg_label: str) -> dict:
    def f1_for(lbl: str) -> tuple[float, float]:
        tp = sum(1 for g, p in pairs if g == lbl and p == lbl)
        fp = sum(1 for g, p in pairs if g != lbl and p == lbl)
        fn = sum(1 for g, p in pairs if g == lbl and p != lbl)
        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return f1, rec

    f1_p, rec_p = f1_for(pos_label)
    f1_n, rec_n = f1_for(neg_label)
    return {
        "macro_f1_pct": round(100.0 * 0.5 * (f1_p + f1_n), 2),
        f"{pos_label}_recall_pct": round(100.0 * rec_p, 2),
        f"{neg_label}_recall_pct": round(100.0 * rec_n, 2),
    }


def cluster_bootstrap_ci(
    by_cluster: dict[str, list[int]],
    n_boot: int = 2000,
    seed: int = 20261228,
) -> dict:
    keys = sorted(by_cluster.keys())
    total_n = sum(len(by_cluster[k]) for k in keys)
    total_c = sum(sum(by_cluster[k]) for k in keys)
    acc = 100.0 * total_c / max(1, total_n)
    if not keys or n_boot <= 0:
        return {
            "correct": int(total_c),
            "n": int(total_n),
            "n_clusters": len(keys),
            "acc_pct": round(float(acc), 2),
            "ci95_pct": [round(float(acc), 2), round(float(acc), 2)],
        }
    rng = np.random.default_rng(seed)
    counts = np.array([len(by_cluster[k]) for k in keys], dtype=np.float64)
    sums = np.array([sum(by_cluster[k]) for k in keys], dtype=np.float64)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    b_acc = 100.0 * sums[idx].sum(axis=1) / np.maximum(1.0, counts[idx].sum(axis=1))
    lo, hi = np.percentile(b_acc, [2.5, 97.5])
    return {
        "correct": int(total_c),
        "n": int(total_n),
        "n_clusters": len(keys),
        "acc_pct": round(float(acc), 2),
        "ci95_pct": [round(float(lo), 2), round(float(hi), 2)],
    }


def evaluate_dataset(
    dataset_path: Path,
    preds_path: Path,
    *,
    subset: str = "all",
    level: str = "all",
    n_boot: int = 2000,
    summary_out: Path | None = None,
    scored_out: Path | None = None,
) -> dict:
    subset_map = {
        "all": None,
        "core": "SpheraQA-Core",
        "realworld_a": "SpheraQA-RealWorld-A",
        "realworld_b": "SpheraQA-RealWorld-B",
    }
    target_subset = subset_map[subset]

    dataset: list[dict] = []
    seen_ids: set[str] = set()
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            it = json.loads(line)
            assert TASK_TO_LEVEL.get(it["task"]) == it["level"], f"Invalid task/level: {it['id']}"
            if target_subset and it["subset"] != target_subset:
                continue
            if level != "all" and it["level"] != level:
                continue
            assert it["id"] not in seen_ids, f"Duplicate dataset id: {it['id']}"
            seen_ids.add(it["id"])
            dataset.append(it)
    if not dataset:
        raise ValueError("Selected question set is empty")

    preds: dict[str, str] = {}
    with preds_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            qid = r.get("id") or r.get("item_id") or r.get("question_id")
            if qid not in seen_ids:
                continue
            assert qid not in preds, f"Duplicate prediction id: {qid}"
            if r.get("capped") is True:
                preds[qid] = ""
            else:
                val = r.get("predicted_answer", r.get("prediction", r.get("response", "")))
                preds[qid] = "" if val is None else str(val)

    missing = seen_ids - set(preds.keys())
    if missing:
        raise ValueError(f"Missing {len(missing)} predictions (first 5: {sorted(missing)[:5]})")

    by_cl_all: dict[str, list[int]] = collections.defaultdict(list)
    by_sub_cl: dict[str, dict[str, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    by_lvl_cl: dict[str, dict[str, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    by_task: dict[str, list[int]] = collections.defaultdict(list)
    by_sub_lvl: dict[str, dict[str, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    by_sub_task: dict[str, dict[str, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    by_domain: dict[str, list[int]] = collections.defaultdict(list)

    scalar_errs: dict[str, list[float]] = collections.defaultdict(list)
    e3d_vals: list[float] = []
    asr_wers: list[float] = []
    cat_pairs: dict[str, list[tuple[str, str | None]]] = collections.defaultdict(list)

    h3v_by_block: dict[str, dict[str, int]] = collections.defaultdict(dict)
    eqw_by_grp: dict[str, dict[str, int]] = collections.defaultdict(dict)
    sp2_by_grp: dict[str, dict[int, int]] = collections.defaultdict(dict)

    scored_rows: list[dict] = []
    valid_cnt = 0

    for it in dataset:
        res = score_single_item(preds[it["id"]], it)
        s = int(res["score"])
        valid_cnt += int(res["valid"])
        cl_key = (
            it.get("pair_group_id")
            or it.get("equal_w_group_id")
            or it.get("block_id")
            or it.get("recording_id")
            or it["id"]
        )
        sub = it["subset"]
        lvl = it["level"]
        tsk = it["task"]

        by_cl_all[cl_key].append(s)
        by_sub_cl[sub][cl_key].append(s)
        by_lvl_cl[lvl][cl_key].append(s)
        by_task[tsk].append(s)
        by_sub_lvl[sub][lvl].append(s)
        by_sub_task[sub][tsk].append(s)
        by_domain[it.get("domain", "unknown")].append(s)

        sm = it.get("sub_metric", "")
        if it["scoring"]["mode"] == "scalar" and res.get("error") is not None:
            scalar_errs[f"{sub}:{it['scoring']['quantity']}"].append(float(res["error"]))
        elif it["scoring"]["mode"] == "json_coords" and res.get("errors"):
            e3d_vals.append(float(res["errors"]["e3d_m"]))
        elif it["scoring"]["mode"] == "wer_threshold":
            asr_wers.append(float(res.get("wer", 1.0)))

        if sm in ("cat_front_back", "cat_up_down", "cat_left_right", "cat_near_far", "movement_status"):
            cat_pairs[sm].append((it["scoring"]["value"], res.get("parsed")))

        if "block_id" in it and "view" in it:
            tkey = f"{it['block_id']}:{round(float(it['scoring']['value']), 2)}"
            h3v_by_block[tkey][it["view"]] = s
        if "equal_w_group_id" in it and "equal_w_variant" in it:
            eqw_by_grp[it["equal_w_group_id"]][it["equal_w_variant"]] = s
        if "pair_group_id" in it and "target_speaker_slot" in it:
            sp2_by_grp[it["pair_group_id"]][int(it["target_speaker_slot"])] = s

        scored_rows.append({
            "id": it["id"],
            "subset": sub,
            "level": lvl,
            "task": tsk,
            "sub_metric": sm,
            **res,
        })

    if scored_out:
        scored_out.parent.mkdir(parents=True, exist_ok=True)
        with scored_out.open("w", encoding="utf-8") as fh:
            for sr in scored_rows:
                fh.write(json.dumps(sr, ensure_ascii=False) + "\n")

    def _acc(vals: list[int]) -> dict:
        return {"correct": sum(vals), "n": len(vals), "acc_pct": round(100.0 * sum(vals) / max(1, len(vals)), 2)}

    def _err_stats(vals: list[float]) -> dict:
        return {
            "n": len(vals),
            "mae": round(float(np.mean(vals)), 3),
            "median": round(float(np.median(vals)), 3),
        }

    summary = {
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "subset_filter": subset,
        "level_filter": level,
        "total_questions": len(dataset),
        "valid_rate_pct": round(100.0 * valid_cnt / max(1, len(dataset)), 2),
        "overall": cluster_bootstrap_ci(by_cl_all, n_boot=n_boot),
        "by_subset": {k: cluster_bootstrap_ci(v, n_boot=n_boot) for k, v in sorted(by_sub_cl.items())},
        "by_level": {k: cluster_bootstrap_ci(v, n_boot=n_boot) for k, v in sorted(by_lvl_cl.items())},
        "by_task": {k: _acc(v) for k, v in sorted(by_task.items())},
        "by_subset_level": {
            s: {l: _acc(vs) for l, vs in sorted(ld.items())} for s, ld in sorted(by_sub_lvl.items())
        },
        "by_subset_task": {
            s: {t: _acc(vs) for t, vs in sorted(td.items())} for s, td in sorted(by_sub_task.items())
        },
        "by_domain": {d: _acc(v) for d, v in sorted(by_domain.items())},
        "continuous_errors": {
            **{k: _err_stats(v) for k, v in sorted(scalar_errs.items())},
            **({"json_coords_3d_m": _err_stats(e3d_vals)} if e3d_vals else {}),
            **({"target_speech_mean_wer": round(float(np.mean(asr_wers)), 4)} if asr_wers else {}),
        },
        "categorical_f1": {
            k: binary_macro_f1(cat_pairs[k], pos, neg)
            for k, (pos, neg) in (
                ("cat_front_back", ("front", "back")),
                ("cat_up_down", ("up", "down")),
                ("cat_left_right", ("left", "right")),
                ("cat_near_far", ("near", "far")),
                ("movement_status", ("stationary", "moving")),
            )
            if cat_pairs.get(k)
        },
    }
    if h3v_by_block or eqw_by_grp or sp2_by_grp:
        diag: dict[str, float] = {}
        if h3v_by_block:
            diag["height_3view_all3_triad_pct"] = round(
                100.0 * sum(1 for vd in h3v_by_block.values() if set(vd) == {"base", "radius", "elevation"} and all(vd.values()))
                / max(1, len(h3v_by_block)),
                2,
            )
        if eqw_by_grp:
            diag["equal_w_both_correct_pct"] = round(
                100.0 * sum(1 for vd in eqw_by_grp.values() if set(vd) == {"base", "rotate"} and all(vd.values()))
                / max(1, len(eqw_by_grp)),
                2,
            )
        if sp2_by_grp:
            diag["target_speech_both_correct_pct"] = round(
                100.0 * sum(1 for vd in sp2_by_grp.values() if set(vd) == {0, 1} and all(vd.values()))
                / max(1, len(sp2_by_grp)),
                2,
            )
        summary["paired_causal_diagnostics"] = diag

    if summary_out:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("spheraqa.jsonl"))
    parser.add_argument("--predictions", "-i", type=Path, required=True)
    parser.add_argument("--subset", choices=("all", "core", "realworld_a", "realworld_b"), default="all")
    parser.add_argument("--level", choices=("all", "L1", "L2", "L3"), default="all")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--output", "-o", type=Path)
    parser.add_argument("--scored-out", type=Path)
    parser.add_argument("--show-tasks", action="store_true")
    args = parser.parse_args()

    res = evaluate_dataset(
        args.dataset,
        args.predictions,
        subset=args.subset,
        level=args.level,
        n_boot=args.bootstrap,
        summary_out=args.output,
        scored_out=args.scored_out,
    )
    print(json.dumps({
        "overall": res["overall"],
        "valid_rate_pct": res["valid_rate_pct"],
        "by_subset": res["by_subset"],
        "by_level": res["by_level"],
    }, indent=2, ensure_ascii=False))
    if args.show_tasks:
        print("\ntask\tcorrect\ttotal\tacc_pct")
        for task, stat in res["by_task"].items():
            print(f"{task}\t{stat['correct']}\t{stat['n']}\t{stat['acc_pct']:.2f}")


if __name__ == "__main__":
    main()
