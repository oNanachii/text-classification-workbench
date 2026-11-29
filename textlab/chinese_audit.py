"""Offline reconciliation of a frozen Chinese request ledger, with no model calls."""

from collections import Counter
from datetime import datetime
from decimal import Decimal
import json
from zoneinfo import ZoneInfo

from textlab.chinese_teacher import payload
from textlab.dataflow import canonical, sha

SCALE = 100_000_000


def audit_ledger(db, plan, rows):
    expected = {r["id"]: r for r in rows}
    if len(expected) != len(rows) or len(rows) != plan["rows"]:
        raise ValueError("audit population differs from frozen denominator")
    calls = {r["id"]: r for r in db.execute("SELECT * FROM calls")}
    if not set(calls) <= set(expected):
        raise ValueError("ledger contains a non-cohort ID")
    opening = set()
    finished = set()
    cap = Decimal(plan["cap_yuan"]) * SCALE
    liability = peak_exposure = confirmed_yuan_units = 0
    stopped = False
    usage = Counter()
    for event in db.execute("SELECT sample_id,kind FROM events ORDER BY seq"):
        key, kind = event
        if key not in calls:
            raise ValueError("event references missing provider attempt")
        row = calls[key]
        if kind == "reserve":
            request = payload(plan["system_prompt"], expected[key]["text"])
            encoded = canonical(request)
            reserve = ((len(encoded) + 4096) * 2 + 32 * 8) * 100
            if (
                stopped
                or key in opening
                or sha(encoded) != row["request_sha256"]
                or row["reserved"] != reserve
                or liability + reserve > cap
            ):
                raise ValueError("reservation, identity, stop order or budget mismatch")
            opening.add(key)
            liability += reserve
        elif kind == "finish":
            if key not in opening or key in finished:
                raise ValueError("unexpected completion sequence")
            finished.add(key)
            answer = json.loads(row["answer"])
            if answer.get("label") not in [None, *plan["labels"]]:
                raise ValueError("result label outside frozen schema")
            raw = answer["usage"]
            if raw is None:
                if row["status"] != "unknown" or row["peak"] is not None or row["cost"] is not None:
                    raise ValueError("unknown result released its reservation")
                stopped = True
                continue
            p, c, h, m = (
                raw[x]
                for x in (
                    "prompt_tokens",
                    "completion_tokens",
                    "prompt_cache_hit_tokens",
                    "prompt_cache_miss_tokens",
                )
            )
            if (
                any(type(v) is not int or v < 0 for v in raw.values())
                or p != h + m
                or raw["total_tokens"] != p + c
                or c > 32
            ):
                raise ValueError("inconsistent reported token counts")
            peak = h * 4 + m * 200 + c * 800
            t = datetime.fromisoformat(row["created"]).astimezone(ZoneInfo("Asia/Shanghai"))
            rate_peak = t.weekday() < 5 and (9 <= t.hour < 12 or 14 <= t.hour < 18)
            priced = peak if rate_peak else peak // 2
            state = "confirmed" if peak <= row["reserved"] else "overrun"
            if row["status"] != state or row["peak"] != peak or row["cost"] != priced:
                raise ValueError("stored cost differs from request-time public tariff")
            stopped |= state == "overrun"
            confirmed_yuan_units += priced
            usage.update(raw)
            liability += peak - row["reserved"]
        else:
            raise ValueError("unknown ledger event type")
        peak_exposure = max(peak_exposure, liability)
    if set(calls) != opening or any(
        calls[k]["status"] not in {"unknown", "reserved"} for k in opening - finished
    ):
        raise ValueError("attempts do not match the event stream")
    return {
        "verified": True,
        "paid_attempts": len(calls),
        "unattempted": len(rows) - len(calls),
        "confirmed_calls": sum(v["cost"] is not None for v in calls.values()),
        "known_provider_tokens": dict(usage),
        "known_cny": str(Decimal(confirmed_yuan_units) / SCALE),
        "maximum_cny_exposure": str(Decimal(peak_exposure) / SCALE),
        "final_cny_exposure": str(Decimal(liability) / SCALE),
    }
