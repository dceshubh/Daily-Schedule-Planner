"""
SQLite persistence layer for Daily Schedule Planner.
Everything is stored as JSON blobs + indexed columns for fast queries.
No ORM — explicit, auditable, easy to evolve.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, time
from pathlib import Path
from typing import Optional
from uuid import UUID

from core.models import (
    Activity,
    Category,
    DayPlan,
    Priority,
    ProductivityStats,
    Status,
)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

DB_PATH = Path(__file__).parent.parent / "data" / "planner.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def adapt_time(t: time) -> str:
    return t.strftime("%H:%M")


def convert_time(s: bytes) -> time:
    return datetime.strptime(s.decode(), "%H:%M").time()


def adapt_date(d: date) -> str:
    return d.isoformat()


def convert_date(s: bytes) -> date:
    return date.fromisoformat(s.decode())


sqlite3.register_adapter(time, adapt_time)
sqlite3.register_converter("TIME", convert_time)
sqlite3.register_adapter(date, adapt_date)
sqlite3.register_converter("DATE", convert_date)


# --------------------------------------------------------------------------- #
# Connection helpers
# --------------------------------------------------------------------------- #

@contextmanager
def get_conn() -> sqlite3.Connection:
    """Context manager that gives a connection with sane defaults."""
    conn = sqlite3.connect(
        DB_PATH,
        detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
        timeout=30.0,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Idempotent schema creation. Safe to call on every startup."""
    with get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS day_plans (
                plan_date       DATE PRIMARY KEY,
                wake_time       TIME NOT NULL DEFAULT '07:00',
                sleep_time      TIME NOT NULL DEFAULT '23:00',
                notes           TEXT,
                reflection_completed INTEGER NOT NULL DEFAULT 0,
                created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS activities (
                id                  TEXT PRIMARY KEY,
                plan_date           DATE NOT NULL,
                start_time          TIME NOT NULL,
                end_time            TIME NOT NULL,
                title               TEXT NOT NULL,
                description         TEXT,
                category            TEXT NOT NULL,
                priority            INTEGER NOT NULL DEFAULT 3,
                status              TEXT NOT NULL DEFAULT 'pending',
                completion_pct      INTEGER NOT NULL DEFAULT 0,
                notes               TEXT,
                actual_start        TIME,
                actual_duration_min INTEGER,
                source              TEXT NOT NULL DEFAULT 'user',
                created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (plan_date) REFERENCES day_plans (plan_date) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_activities_date ON activities (plan_date);
            CREATE INDEX IF NOT EXISTS idx_activities_category ON activities (category);
            CREATE INDEX IF NOT EXISTS idx_activities_status ON activities (status);

            -- Simple audit / history table for future "undo" or analytics
            CREATE TABLE IF NOT EXISTS activity_events (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                activity_id TEXT NOT NULL,
                plan_date   DATE NOT NULL,
                event_type  TEXT NOT NULL,   -- 'created', 'status_changed', 'rescheduled', 'time_edited'
                payload     TEXT,            -- JSON blob of what changed
                created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # Lightweight migration: ensure columns exist (for evolving schema)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(activities)").fetchall()}
        if "source" not in cols:
            conn.execute("ALTER TABLE activities ADD COLUMN source TEXT NOT NULL DEFAULT 'user'")


# --------------------------------------------------------------------------- #
# Serialization helpers
# --------------------------------------------------------------------------- #

def _activity_to_row(a: Activity, plan_date: date) -> dict:
    return {
        "id": str(a.id),
        "plan_date": plan_date,
        "start_time": a.start_time,
        "end_time": a.end_time,
        "title": a.title,
        "description": a.description,
        "category": a.category.value,
        "priority": a.priority.value,
        "status": a.status.value,
        "completion_pct": a.completion_pct,
        "notes": a.notes,
        "actual_start": a.actual_start,
        "actual_duration_min": a.actual_duration_min,
        "source": a.source,
    }


def _row_to_activity(row: sqlite3.Row) -> Activity:
    return Activity(
        id=UUID(row["id"]),
        start_time=row["start_time"],
        end_time=row["end_time"],
        title=row["title"],
        description=row["description"],
        category=Category(row["category"]),
        priority=Priority(row["priority"]),
        status=Status(row["status"]),
        completion_pct=row["completion_pct"],
        notes=row["notes"],
        actual_start=row["actual_start"],
        actual_duration_min=row["actual_duration_min"],
        source=row["source"],
    )


def _dayplan_from_rows(plan_date: date, plan_row: Optional[sqlite3.Row], act_rows: list[sqlite3.Row]) -> DayPlan:
    if plan_row:
        dp = DayPlan(
            plan_date=plan_date,
            wake_time=plan_row["wake_time"],
            sleep_time=plan_row["sleep_time"],
            notes=plan_row["notes"],
            reflection_completed=bool(plan_row["reflection_completed"]),
        )
    else:
        dp = DayPlan(plan_date=plan_date)

    dp.activities = [_row_to_activity(r) for r in act_rows]
    return dp


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def get_day_plan(d: date) -> DayPlan:
    """Load a full day (creates empty shell if never seen before)."""
    init_db()
    with get_conn() as conn:
        plan_row = conn.execute(
            "SELECT * FROM day_plans WHERE plan_date = ?", (d,)
        ).fetchone()
        act_rows = conn.execute(
            "SELECT * FROM activities WHERE plan_date = ? ORDER BY start_time",
            (d,),
        ).fetchall()
    return _dayplan_from_rows(d, plan_row, act_rows)


def save_day_plan(dp: DayPlan) -> None:
    """Upsert the day header + replace all activities (simplest correct strategy)."""
    init_db()
    with get_conn() as conn:
        # Upsert header
        conn.execute(
            """
            INSERT INTO day_plans (plan_date, wake_time, sleep_time, notes, reflection_completed, updated_at)
            VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(plan_date) DO UPDATE SET
                wake_time = excluded.wake_time,
                sleep_time = excluded.sleep_time,
                notes = excluded.notes,
                reflection_completed = excluded.reflection_completed,
                updated_at = CURRENT_TIMESTAMP
            """,
            (dp.plan_date, dp.wake_time, dp.sleep_time, dp.notes, int(dp.reflection_completed)),
        )

        # Replace activities atomically
        conn.execute("DELETE FROM activities WHERE plan_date = ?", (dp.plan_date,))
        if dp.activities:
            rows = [_activity_to_row(a, dp.plan_date) for a in dp.activities]
            conn.executemany(
                """
                INSERT INTO activities (
                    id, plan_date, start_time, end_time, title, description,
                    category, priority, status, completion_pct, notes,
                    actual_start, actual_duration_min, source, updated_at
                ) VALUES (
                    :id, :plan_date, :start_time, :end_time, :title, :description,
                    :category, :priority, :status, :completion_pct, :notes,
                    :actual_start, :actual_duration_min, :source, CURRENT_TIMESTAMP
                )
                """,
                rows,
            )


def update_activity(dp: DayPlan, updated: Activity) -> None:
    """Update single activity in place (more efficient than full rewrite for small changes)."""
    # For v1 we just rewrite the whole day — it's tiny. Can optimize later.
    for i, a in enumerate(dp.activities):
        if a.id == updated.id:
            dp.activities[i] = updated
            break
    save_day_plan(dp)


def delete_activity(dp: DayPlan, activity_id: UUID) -> bool:
    removed = dp.remove_activity(activity_id)
    if removed:
        save_day_plan(dp)
    return removed


def list_dates_with_plans(limit: int = 60) -> list[date]:
    """Most recent dates that have at least one activity (for history picker)."""
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT plan_date FROM day_plans
            WHERE plan_date IN (SELECT DISTINCT plan_date FROM activities)
            ORDER BY plan_date DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [r["plan_date"] for r in rows]


# --------------------------------------------------------------------------- #
# Stats & Analytics (the heart of the dashboard)
# --------------------------------------------------------------------------- #

def get_productivity_stats(start: date, end: date) -> ProductivityStats:
    """
    Compute rich metrics across a date range.
    This is deliberately pure Python + a few queries so it's easy to understand and extend.
    """
    init_db()
    with get_conn() as conn:
        # Load all activities in range
        rows = conn.execute(
            """
            SELECT a.* FROM activities a
            WHERE a.plan_date BETWEEN ? AND ?
            ORDER BY a.plan_date, a.start_time
            """,
            (start, end),
        ).fetchall()

    if not rows:
        return ProductivityStats(
            period_start=start,
            period_end=end,
            days_count=0,
            avg_completion_rate=0.0,
            total_deep_work_planned_hrs=0.0,
            total_deep_work_completed_hrs=0.0,
            deep_work_efficiency=0.0,
            avg_plan_accuracy=0.0,
            category_breakdown={},
        )

    # Group by day
    from collections import defaultdict

    by_day: dict[date, list[sqlite3.Row]] = defaultdict(list)
    for r in rows:
        by_day[r["plan_date"]].append(r)

    day_completions: list[tuple[date, float, float, float]] = []
    all_actual_ratios: list[float] = []
    cat_planned: dict[str, float] = defaultdict(float)
    cat_completed: dict[str, float] = defaultdict(float)

    deep_categories = {"Work", "Education"}

    for d, acts in by_day.items():
        total_eff = 0.0
        total_planned = 0
        deep_planned = 0
        deep_completed = 0

        for r in acts:
            dur = int(
                (datetime.combine(d, r["end_time"]) - datetime.combine(d, r["start_time"])).total_seconds()
                / 60
            )
            total_planned += dur

            if r["category"] in deep_categories:
                deep_planned += dur

            eff = 0.0
            if r["status"] == "done":
                eff = 1.0
            elif r["status"] == "partial":
                eff = r["completion_pct"] / 100.0

            total_eff += eff

            if r["category"] in deep_categories:
                deep_completed += int(dur * eff)

            # Reality tracking
            if r["actual_duration_min"] and dur > 0:
                ratio = r["actual_duration_min"] / dur
                all_actual_ratios.append(max(0.3, min(3.0, ratio)))  # clamp crazy outliers

            cat_planned[r["category"]] += dur / 60.0
            cat_completed[r["category"]] += (dur * eff) / 60.0

        completion_rate = total_eff / len(acts) if acts else 0.0
        day_completions.append((d, completion_rate, deep_planned / 60.0, deep_completed / 60.0))

    days_count = len(by_day)
    avg_completion = sum(c[1] for c in day_completions) / days_count if days_count else 0.0

    total_deep_planned = sum(c[2] for c in day_completions)
    total_deep_completed = sum(c[3] for c in day_completions)
    dw_eff = total_deep_completed / total_deep_planned if total_deep_planned > 0 else 0.0

    plan_acc = sum(all_actual_ratios) / len(all_actual_ratios) if all_actual_ratios else 1.0

    # Category breakdown
    cat_breakdown = {}
    for cat in cat_planned:
        planned = cat_planned[cat]
        completed = cat_completed.get(cat, 0.0)
        cat_breakdown[cat] = {
            "planned_hrs": round(planned, 1),
            "completed_hrs": round(completed, 1),
            "rate": round(completed / planned, 3) if planned > 0 else 0.0,
        }

    # Streaks (simple current + best)
    sorted_days = sorted(by_day.keys())
    current_streak = 0
    best_streak = 0
    running = 0
    prev = None
    for d in sorted_days:
        if prev is None or (d - prev).days == 1:
            running += 1
        else:
            best_streak = max(best_streak, running)
            running = 1
        prev = d
        current_streak = running
    best_streak = max(best_streak, running)

    best_day = max(day_completions, key=lambda x: x[1])[0] if day_completions else None
    worst_day = min(day_completions, key=lambda x: x[1])[0] if day_completions else None

    return ProductivityStats(
        period_start=start,
        period_end=end,
        days_count=days_count,
        avg_completion_rate=round(avg_completion, 3),
        total_deep_work_planned_hrs=round(total_deep_planned, 1),
        total_deep_work_completed_hrs=round(total_deep_completed, 1),
        deep_work_efficiency=round(dw_eff, 3),
        avg_plan_accuracy=round(plan_acc, 3),
        category_breakdown=cat_breakdown,
        best_day=best_day,
        worst_day=worst_day,
        streak_current=current_streak,
        streak_best=best_streak,
    )


def log_activity_event(activity_id: UUID, plan_date: date, event_type: str, payload: dict) -> None:
    """Lightweight event sourcing for future richer analytics."""
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO activity_events (activity_id, plan_date, event_type, payload) VALUES (?, ?, ?, ?)",
            (str(activity_id), plan_date, event_type, json.dumps(payload)),
        )


# --------------------------------------------------------------------------- #
# Seed data for first-run delight
# --------------------------------------------------------------------------- #

def seed_sample_data(force: bool = False) -> None:
    """Seed only a minimal placeholder for *today* if the DB has no activities at all.
    No more historical fake data for past days.
    """
    today = date.today()

    with get_conn() as conn:
        count = conn.execute("SELECT COUNT(*) FROM activities").fetchone()[0]
        if count > 0 and not force:
            return

    # Only seed a very light starter for today if completely empty
    today_plan = DayPlan(plan_date=today)
    # Leave it empty so user starts clean with their own data.
    # Optionally add one example if you want, but better to stay empty.
    save_day_plan(today_plan)


# --------------------------------------------------------------------------- #
# Analysis / Reporting helpers
# --------------------------------------------------------------------------- #

def get_activities_in_range(start: date, end: date) -> list[dict]:
    """
    Returns flattened list of activities in [start, end] inclusive.
    Each item has 'plan_date' + all activity fields for easy pandas analysis.
    """
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT a.*, dp.plan_date
            FROM activities a
            JOIN day_plans dp ON a.plan_date = dp.plan_date
            WHERE a.plan_date BETWEEN ? AND ?
            ORDER BY a.plan_date, a.start_time
            """,
            (start, end)
        ).fetchall()

    result = []
    for r in rows:
        result.append({
            "plan_date": r["plan_date"],
            "id": r["id"],
            "start_time": r["start_time"],
            "end_time": r["end_time"],
            "title": r["title"],
            "category": r["category"],
            "priority": r["priority"],
            "status": r["status"],
            "completion_pct": r["completion_pct"],
            "actual_duration_min": r["actual_duration_min"] or 0,
            "planned_duration": int(
                (datetime.combine(r["plan_date"], r["end_time"]) - 
                 datetime.combine(r["plan_date"], r["start_time"])).total_seconds() / 60
            )
        })
    return result
