"""
Charades weak labeling for 'speaking' vs background.

Charades provides 157 action classes (c000..) with temporal intervals in CSV.
There is no single 'speaking' label; we match class *descriptions* against
keywords (config.speaking_class_keywords) and union matching intervals.
"""
from __future__ import annotations

import csv
import logging
import re
from pathlib import Path
from typing import Iterable

from config import AppConfig

log = logging.getLogger(__name__)


def load_class_descriptions(classes_txt: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in classes_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            out[parts[0].strip()] = parts[1].strip()
        elif len(parts) == 1:
            out[parts[0].strip()] = ""
    return out


def speaking_class_ids(descriptions: dict[str, str], keywords: Iterable[str]) -> set[str]:
    kws = [k.lower() for k in keywords]
    matched: set[str] = set()
    for cid, desc in descriptions.items():
        d = desc.lower()
        if any(k in d for k in kws):
            matched.add(cid)
    log.info("Speaking-related class ids: %d (e.g. %s)", len(matched), sorted(matched)[:8])
    return matched


def parse_actions_field(actions: str) -> list[tuple[str, float, float]]:
    """Return list of (class_id, start_sec, end_sec)."""
    if not actions or not str(actions).strip():
        return []
    out: list[tuple[str, float, float]] = []
    for part in str(actions).split(";"):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(c\d{3})\s+([\d.]+)\s+([\d.]+)$", part)
        if m:
            out.append((m.group(1), float(m.group(2)), float(m.group(3))))
        else:
            toks = part.split()
            if len(toks) >= 3 and toks[0].startswith("c"):
                try:
                    out.append((toks[0], float(toks[1]), float(toks[2])))
                except ValueError:
                    continue
    return out


def merge_intervals(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not ivs:
        return []
    ivs = sorted(ivs, key=lambda x: x[0])
    merged = [ivs[0]]
    for s, e in ivs[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def positive_speaking_intervals_for_video(
    actions: str,
    speaking_ids: set[str],
) -> list[tuple[float, float]]:
    raw: list[tuple[float, float]] = []
    for cid, s, e in parse_actions_field(actions):
        if cid in speaking_ids and e > s:
            raw.append((s, e))
    return merge_intervals(raw)


def label_for_time(t: float, positives: list[tuple[float, float]]) -> int:
    for s, e in positives:
        if s <= t < e:
            return 1
    return 0
