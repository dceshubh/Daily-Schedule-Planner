"""
Pure scheduling logic: conflict detection, intelligent merging, rescheduling, auto-slotting.
No LLM calls here — those live in ai.py. This module is deterministic and fast.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Optional
from uuid import UUID

from core.models import Activity, Category, DayPlan, Priority, Status


# --------------------------------------------------------------------------- #
# Core invariants
# --------------------------------------------------------------------------- #

MIN_BUFFER_MIN = 5          # Minimum gap we like between blocks
LUNCH_DEFAULT = (time(12, 30), time(13, 15))
DEEP_WORK_MAX_MIN = 120     # Warn if someone stacks >2h without break


def detect_conflicts(plan: DayPlan) -> list[tuple[Activity, Activity]]:
    """Return overlapping (earlier, later) pairs. Sorted by start time."""
    acts = plan.sorted_activities
    conflicts = []
    for i in range(len(acts) - 1):
        a, b = acts[i], acts[i + 1]
        if a.end_time > b.start_time:
            conflicts.append((a, b))
    return conflicts


def has_back_to_back_deep_work(plan: DayPlan) -> bool:
    """Two deep-work blocks (Work/Education) with < 10 min gap."""
    deep = (Category.WORK, Category.EDUCATION)
    acts = [a for a in plan.sorted_activities if a.category in deep]
    for i in range(len(acts) - 1):
        gap = (datetime.combine(plan.plan_date, acts[i + 1].start_time) -
               datetime.combine(plan.plan_date, acts[i].end_time)).total_seconds() / 60
        if gap < 10:
            return True
    return False


# --------------------------------------------------------------------------- #
# Merging user input into existing plan
# --------------------------------------------------------------------------- #

def merge_plans(
    existing: DayPlan,
    new_activities: list[Activity],
    mode: str = "intelligent",   # "intelligent" | "replace" | "append"
) -> tuple[DayPlan, list[str]]:
    """
    Merge new activities into existing day.
    Returns (result_plan, warnings)
    """
    warnings: list[str] = []
    result = existing.model_copy(deep=True)

    if mode == "replace":
        result.activities = new_activities
        return result, warnings

    if mode == "append":
        # Just append; caller is responsible for conflict UI
        for na in new_activities:
            result.add_activity(na)
        return result, warnings

    # intelligent mode: try to slot new items without destroying high-priority existing ones
    existing_ids = {a.id for a in result.activities}

    for na in new_activities:
        # If title is very similar to existing, treat as update rather than duplicate
        similar = _find_similar(na, result.activities)
        if similar:
            # Update times / title on the existing one
            similar.start_time = na.start_time
            similar.end_time = na.end_time
            similar.title = na.title
            similar.category = na.category
            similar.priority = max(similar.priority, na.priority)  # never downgrade
            warnings.append(f"Updated existing block: {similar.title}")
            continue

        # Otherwise insert at the right place
        result.add_activity(na)

    # Re-sort is automatic in property, but we may still have conflicts now
    conflicts = detect_conflicts(result)
    if conflicts:
        warnings.append(f"After merge: {len(conflicts)} conflict(s) remain. Resolve before saving.")

    return result, warnings


def _find_similar(new_act: Activity, existing: list[Activity], threshold: float = 0.6) -> Optional[Activity]:
    """Very simple title similarity. Good enough for v1."""
    new_words = set(new_act.title.lower().split())
    for ex in existing:
        ex_words = set(ex.title.lower().split())
        if not new_words or not ex_words:
            continue
        overlap = len(new_words & ex_words) / max(len(new_words), len(ex_words))
        if overlap >= threshold:
            return ex
    return None


# --------------------------------------------------------------------------- #
# Rescheduling helpers (used by UI when user marks partial / not-done)
# --------------------------------------------------------------------------- #

def create_rescheduled_activity(
    original: Activity,
    new_date: date,
    new_start: time,
    new_duration_min: Optional[int] = None,
    keep_notes: bool = True,
) -> Activity:
    """
    Create a fresh copy of an activity moved to a (possibly different) day and time.
    Carries over title, category, priority, notes, but resets status.
    """
    dur = new_duration_min or original.planned_duration_min
    new_end_dt = datetime.combine(new_date, new_start) + timedelta(minutes=dur)
    new_end = new_end_dt.time()

    return Activity(
        start_time=new_start,
        end_time=new_end,
        title=original.title,
        description=original.description,
        category=original.category,
        priority=original.priority,
        status=Status.PENDING,
        completion_pct=0,
        notes=original.notes if keep_notes else None,
        source="carried_over",
    )


def suggest_reschedule_slots(
    target_date: date,
    duration_min: int,
    existing_plan: Optional[DayPlan] = None,
    preferred_start: Optional[time] = None,
) -> list[tuple[time, time, str]]:
    """
    Propose 3-4 sensible slots on target_date for a task of given duration.
    Respects existing plan gaps and lunch.
    Returns list of (start, end, label)
    """
    suggestions: list[tuple[time, time, str]] = []

    # Default day bounds
    day_start = time(8, 0)
    day_end = time(21, 30)

    if existing_plan:
        day_start = existing_plan.wake_time
        day_end = existing_plan.sleep_time

    occupied: list[tuple[time, time]] = []
    if existing_plan:
        occupied = [(a.start_time, a.end_time) for a in existing_plan.sorted_activities]

    def is_free(start: time, end: time) -> bool:
        for s, e in occupied:
            if not (end <= s or start >= e):
                return False
        return True

    # 1. Preferred time if given and free
    if preferred_start:
        end = (datetime.combine(target_date, preferred_start) + timedelta(minutes=duration_min)).time()
        if is_free(preferred_start, end) and end <= day_end:
            suggestions.append((preferred_start, end, "Your original time"))

    # 2. Morning deep-work slot (first big gap after wake)
    candidate = max(day_start, time(8, 30))
    for _ in range(6):
        end = (datetime.combine(target_date, candidate) + timedelta(minutes=duration_min)).time()
        if end > day_end:
            break
        if is_free(candidate, end):
            suggestions.append((candidate, end, "Morning focus block"))
            break
        candidate = (datetime.combine(target_date, candidate) + timedelta(minutes=30)).time()

    # 3. Post-lunch slot
    lunch_end = time(14, 0)
    for offset in (0, 30, 60):
        c = (datetime.combine(target_date, lunch_end) + timedelta(minutes=offset)).time()
        e = (datetime.combine(target_date, c) + timedelta(minutes=duration_min)).time()
        if e <= day_end and is_free(c, e):
            suggestions.append((c, e, "Afternoon slot"))
            break

    # 4. Early evening (if not travel/personal)
    eve = time(17, 30)
    e_end = (datetime.combine(target_date, eve) + timedelta(minutes=duration_min)).time()
    if e_end <= day_end and is_free(eve, e_end):
        suggestions.append((eve, e_end, "Early evening"))

    # Dedup + limit
    seen = set()
    unique = []
    for s in suggestions:
        key = s[0]
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique[:4]


# --------------------------------------------------------------------------- #
# Auto time slotting for brand new plans (when user gives no times)
# --------------------------------------------------------------------------- #

def auto_slot_activities(
    activities: list[Activity],
    target_date: date,
    wake: time = time(7, 0),
    sleep: time = time(23, 0),
) -> list[Activity]:
    """
    Assign non-overlapping times to a list of activities that may have no times.
    Respects lunch, adds buffers, protects long deep-work blocks.
    Purely greedy + priority-aware.
    """
    # Sort input by priority desc, then original order
    sorted_input = sorted(
        enumerate(activities),
        key=lambda x: (-x[1].priority.value, x[0]),
    )

    placed: list[Activity] = []
    current = datetime.combine(target_date, wake) + timedelta(minutes=15)  # buffer after wake

    lunch_start, lunch_end = LUNCH_DEFAULT
    lunch_placed = False

    for _, act in sorted_input:
        dur = act.planned_duration_min or 60

        # Respect lunch window for long blocks
        if not lunch_placed and current.time() < lunch_start and (current + timedelta(minutes=dur)).time() > lunch_start:
            # jump over lunch
            current = datetime.combine(target_date, lunch_end) + timedelta(minutes=10)
            lunch_placed = True

        # Add small buffer between blocks
        if placed:
            current += timedelta(minutes=MIN_BUFFER_MIN)

        start = current.time()
        end_dt = current + timedelta(minutes=dur)
        end = end_dt.time()

        if end > sleep:
            # truncate or push warning — for now just cap
            end = sleep

        new_act = act.model_copy(deep=True)
        new_act.start_time = start
        new_act.end_time = end
        placed.append(new_act)
        current = end_dt

    return sorted(placed, key=lambda a: a.start_time)


# --------------------------------------------------------------------------- #
# Utility
# --------------------------------------------------------------------------- #

def clamp_to_day_bounds(act: Activity, wake: time, sleep: time) -> Activity:
    """Ensure activity is inside [wake, sleep]. Mutates copy."""
    a = act.model_copy(deep=True)
    if a.start_time < wake:
        a.start_time = wake
    if a.end_time > sleep:
        a.end_time = sleep
    if a.end_time <= a.start_time:
        a.end_time = (datetime.combine(date.today(), a.start_time) + timedelta(minutes=45)).time()
    return a
