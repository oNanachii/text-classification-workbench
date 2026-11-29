"""Durable one-shot rows and integer CNY reservations for a single frozen Chinese study."""

import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
import sqlite3

import httpx

from textlab import chinese_teacher
from textlab.comparison_budget import PEAK_RATES, estimate_request, price_usage, tariff_rates
from textlab.dataflow import canonical, sha

UNITS = Decimal(100_000_000)


def amount_units(value):
    value = Decimal(str(value))
    scaled = value * UNITS
    if not value.is_finite() or value < 0 or scaled != scaled.to_integral_value() or scaled > 2**62:
        raise ValueError("invalid money amount")
    return int(scaled)


def yuan(value):
    return str(Decimal(value) / UNITS)


@contextmanager
def study_db(directory: Path, plan_id):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "run.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another process owns this study") from None
        path = directory / "study.sqlite"
        connection = sqlite3.connect(path)
        os.chmod(path, 0o600)
        connection.row_factory = sqlite3.Row
        try:
            connection.executescript("""
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS study (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), plan_id TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS calls (
                id TEXT PRIMARY KEY, request_sha256 TEXT NOT NULL, created TEXT NOT NULL,
                reserved INTEGER NOT NULL, status TEXT NOT NULL, cost INTEGER, peak INTEGER,
                answer TEXT
            );
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT NOT NULL, kind TEXT NOT NULL,
                UNIQUE(sample_id,kind)
            );
            CREATE TABLE IF NOT EXISTS local_rows (id TEXT PRIMARY KEY, result TEXT);
            """)
            with connection:
                connection.execute("INSERT OR IGNORE INTO study VALUES(1,?)", (plan_id,))
                if connection.execute("SELECT plan_id FROM study").fetchone()[0] != plan_id:
                    raise ValueError(
                        "this dataset phase is already bound to a different frozen plan"
                    )
                connection.execute("UPDATE calls SET status='unknown' WHERE status='reserved'")
            yield connection
        finally:
            connection.close()


def totals(db):
    row = db.execute("""SELECT count(*) calls, count(cost) confirmed,
       COALESCE(sum(cost),0) cost, COALESCE(sum(peak),0) peak,
       COALESCE(sum(CASE WHEN cost IS NULL THEN reserved ELSE 0 END),0) unknown_reserved
       FROM calls""").fetchone()
    return {
        "calls": row["calls"],
        "confirmed_calls": row["confirmed"],
        "unknown_calls": row["calls"] - row["confirmed"],
        "confirmed_yuan": yuan(row["cost"]),
        "peak_yuan": yuan(row["peak"]),
        "unknown_reserved_yuan": yuan(row["unknown_reserved"]),
        "cap_exposure_yuan": yuan(row["peak"] + row["unknown_reserved"]),
    }


def stopped(db):
    return (
        db.execute("SELECT 1 FROM calls WHERE status IN ('unknown','overrun') LIMIT 1").fetchone()
        is not None
    )


async def dispatch(db, rows, plan, key, *, transport=None):
    if not chinese_teacher.valid_key(key):
        raise ValueError("invalid provider credential")
    seen = {row[0] for row in db.execute("SELECT id FROM calls")}
    pending = iter(row for row in rows if row["id"] not in seen)
    cap = amount_units(plan["cap_yuan"])
    outstanding = amount_units(totals(db)["cap_exposure_yuan"])
    stop_reason = "unknown_or_overrun" if stopped(db) else None
    wait_queue = []
    labels = plan["labels"]
    count = len(seen)

    async with httpx.AsyncClient(
        transport=transport,
        trust_env=False,
        follow_redirects=False,
        limits=httpx.Limits(max_connections=plan["concurrency"]),
    ) as client:

        async def worker(max_completed=None):
            completed = 0
            nonlocal outstanding, stop_reason, count
            while stop_reason is None and (max_completed is None or completed < max_completed):
                row = wait_queue.pop() if wait_queue else next(pending, None)
                if row is None:
                    return
                request = chinese_teacher.payload(plan["system_prompt"], row["text"])
                reserved = amount_units(estimate_request(request)["reservation_peak_yuan"])
                if outstanding + reserved > cap:
                    # Another in-flight worker may release its reservation. The last worker
                    # either continues this row or leaves it demonstrably unattempted.
                    wait_queue.append(row)
                    return
                begin = datetime.now(timezone.utc).isoformat()
                with db:
                    db.execute(
                        "INSERT INTO calls(id,request_sha256,created,reserved,status) "
                        "VALUES(?,?,?,?,?)",
                        (row["id"], sha(canonical(request)), begin, reserved, "reserved"),
                    )
                    db.execute(
                        "INSERT INTO events(sample_id,kind) VALUES(?,'reserve')", (row["id"],)
                    )
                outstanding += reserved
                answer = await chinese_teacher.call(client, key, request, labels)
                cost = peak = None
                state = "unknown"
                if answer["usage"] is not None:
                    cost = amount_units(price_usage(answer["usage"], tariff_rates(begin)))
                    peak = amount_units(price_usage(answer["usage"], PEAK_RATES))
                    state = "confirmed" if peak <= reserved else "overrun"
                    outstanding += peak - reserved
                with db:
                    db.execute(
                        "UPDATE calls SET status=?,cost=?,peak=?,answer=? WHERE id=?",
                        (state, cost, peak, canonical(answer).decode(), row["id"]),
                    )
                    db.execute(
                        "INSERT INTO events(sample_id,kind) VALUES(?,'finish')", (row["id"],)
                    )
                completed += 1
                count += 1
                if count % 250 == 0:
                    print(
                        json.dumps({"finished": count, "known_yuan": totals(db)["confirmed_yuan"]}),
                        flush=True,
                    )
                if state != "confirmed":
                    stop_reason = state

        if not seen:
            await worker(max_completed=1)
        if stop_reason is None:
            await asyncio.gather(*(worker() for _ in range(plan["concurrency"])))
    if wait_queue and stop_reason is None:
        stop_reason = "remaining_budget_below_dispatch_reservation"
    return {"stop_reason": stop_reason, **totals(db)}


def saved_predictions(db):
    result = {}
    for row in db.execute("SELECT id,status,cost,answer FROM calls ORDER BY id"):
        answer = json.loads(row["answer"]) if row["answer"] else {}
        result[row["id"]] = {
            "label": answer.get("label"),
            "usage": answer.get("usage"),
            "cost": yuan(row["cost"]) if row["cost"] is not None else None,
            "error": answer.get("error")
            or ("interrupted_unknown" if row["answer"] is None else None),
            "reported_model": answer.get("reported_model"),
        }
    return result
