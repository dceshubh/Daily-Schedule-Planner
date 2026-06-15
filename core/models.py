"""
Pydantic models for Daily Schedule Planner.
Strong typing + validation everywhere. LLM structured outputs target these.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from enum import Enum
from typing import Literal, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


class Category(str, Enum):
    """Primary classification buckets. LLM is instructed to use only these."""
    WORK = "Work"
    EDUCATION = "Education"
    TRAVEL = "Travel/Outing"
    PERSONAL = "Personal"
    HEALTH = "Health/Fitness"


class Status(str, Enum):
    """Lifecycle of a planned activity."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    PARTIAL = "partial"
    DONE = "done"
    SKIPPED = "skipped"


class Priority(int, Enum):
    """User or LLM-assigned importance. 5 = must happen, 1 = nice to have."""
    CRITICAL = 5
    HIGH = 4
    MEDIUM = 3
    LOW = 2
    OPTIONAL = 1


class Activity(BaseModel):
    """
    Single block in the day.
    All times are naive local time (we assume single timezone for v1).
    """
    id: UUID = Field(default_factory=uuid4)
    start_time: time
    end_time: time
    title: str = Field(min_length=3, max_length=200)
    description: Optional[str] = Field(default=None, max_length=1000)
    category: Category
    priority: Priority = Priority.MEDIUM
    status: Status = Status.PENDING
    completion_pct: int = Field(default=0, ge=0, le=100)
    notes: Optional[str] = Field(default=None, max_length=2000)
    # Reality tracking (filled during/after the day)
    actual_start: Optional[time] = None
    actual_duration_min: Optional[int] = Field(default=None, ge=0, le=1440)
    # For LLM / system use
    source: Literal["user", "ai_suggested", "carried_over"] = "user"

    @field_validator("end_time")
    @classmethod
    def end_after_start(cls, v: time, info) -> time:
        start = info.data.get("start_time")
        if start and v <= start:
            raise ValueError("end_time must be strictly after start_time")
        return v

    @property
    def planned_duration_min(self) -> int:
        """Duration in whole minutes. Handles overnight/cross-midnight blocks (e.g. sleep 22:00-06:00)."""
        today = date.today()
        start_dt = datetime.combine(today, self.start_time)
        end_dt = datetime.combine(today, self.end_time)
        if end_dt <= start_dt:
            # crosses midnight
            end_dt += timedelta(days=1)
        return int((end_dt - start_dt).total_seconds() / 60)

    @property
    def is_finished(self) -> bool:
        return self.status in (Status.DONE, Status.SKIPPED)

    @property
    def effective_completion(self) -> float:
        """0.0 - 1.0 score for stats. Partial counts proportionally."""
        if self.status == Status.DONE:
            return 1.0
        if self.status == Status.PARTIAL:
            return max(0.0, min(1.0, self.completion_pct / 100.0))
        if self.status == Status.SKIPPED:
            return 0.0
        return 0.0

    def mark_done(self) -> None:
        self.status = Status.DONE
        self.completion_pct = 100

    def mark_partial(self, pct: int, actual_min: Optional[int] = None) -> None:
        self.status = Status.PARTIAL
        self.completion_pct = max(0, min(100, pct))
        if actual_min is not None:
            self.actual_duration_min = actual_min

    def mark_skipped(self) -> None:
        self.status = Status.SKIPPED
        self.completion_pct = 0

    def reset_to_pending(self) -> None:
        self.status = Status.PENDING
        self.completion_pct = 0


class DayPlan(BaseModel):
    """Complete schedule for one calendar day."""
    plan_date: date
    activities: list[Activity] = Field(default_factory=list)
    wake_time: time = time(7, 0)
    sleep_time: time = time(23, 0)
    notes: Optional[str] = None  # free-form daily note / reflection
    reflection_completed: bool = False

    @property
    def sorted_activities(self) -> list[Activity]:
        return sorted(self.activities, key=lambda a: a.start_time)

    @property
    def total_planned_min(self) -> int:
        return sum(a.planned_duration_min for a in self.activities)

    @property
    def completion_rate(self) -> float:
        if not self.activities:
            return 0.0
        return sum(a.effective_completion for a in self.activities) / len(self.activities)

    @property
    def deep_work_minutes(self) -> int:
        """Work + Education are considered deep cognitive work."""
        deep = (Category.WORK, Category.EDUCATION)
        return sum(
            a.planned_duration_min for a in self.activities if a.category in deep
        )

    @property
    def deep_work_completed_min(self) -> int:
        deep = (Category.WORK, Category.EDUCATION)
        return sum(
            int(a.planned_duration_min * a.effective_completion)
            for a in self.activities
            if a.category in deep
        )

    def has_conflicts(self) -> bool:
        """Simple non-overlap check. More sophisticated logic lives in scheduler."""
        acts = self.sorted_activities
        for i in range(len(acts) - 1):
            if acts[i].end_time > acts[i + 1].start_time:
                return True
        return False

    def get_conflicts(self) -> list[tuple[Activity, Activity]]:
        """Return overlapping pairs."""
        conflicts = []
        acts = self.sorted_activities
        for i in range(len(acts) - 1):
            if acts[i].end_time > acts[i + 1].start_time:
                conflicts.append((acts[i], acts[i + 1]))
        return conflicts

    def add_activity(self, activity: Activity) -> None:
        self.activities.append(activity)

    def remove_activity(self, activity_id: UUID) -> bool:
        before = len(self.activities)
        self.activities = [a for a in self.activities if a.id != activity_id]
        return len(self.activities) < before

    def get_activity(self, activity_id: UUID) -> Optional[Activity]:
        return next((a for a in self.activities if a.id == activity_id), None)


class ConflictResolution(BaseModel):
    """Represents one proposed way to fix a day's conflicts."""
    description: str
    modified_plan: DayPlan
    rationale: str
    estimated_improvement: str  # e.g. "Removes 2 overlaps, adds 15min buffer"


class ScheduleParseResult(BaseModel):
    """Output from the LLM parser."""
    activities: list[Activity]
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    suggested_wake: Optional[time] = None
    suggested_sleep: Optional[time] = None


class ProductivityStats(BaseModel):
    """Aggregated metrics for a period. Used by UI and LLM insights."""
    period_start: date
    period_end: date
    days_count: int
    avg_completion_rate: float
    total_deep_work_planned_hrs: float
    total_deep_work_completed_hrs: float
    deep_work_efficiency: float  # completed / planned
    avg_plan_accuracy: float     # actual_duration / planned_duration across finished tasks
    category_breakdown: dict[str, dict[str, float]]  # category -> {planned_hrs, completed_hrs, rate}
    best_day: Optional[date] = None
    worst_day: Optional[date] = None
    streak_current: int = 0
    streak_best: int = 0
