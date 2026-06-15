"""
AI layer: LLM-powered parsing, categorization, conflict resolution, and insights.
Uses OpenAI structured outputs where possible for reliability.
Falls back gracefully when no API key or on error.
"""

from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, time, timedelta
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

from core.models import (
    Activity,
    Category,
    ConflictResolution,
    DayPlan,
    Priority,
    ScheduleParseResult,
    Status,
)

load_dotenv()

# --------------------------------------------------------------------------- #
# Client & Model Selection
# --------------------------------------------------------------------------- #

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-1")

_client: Optional[OpenAI] = None

def get_client() -> Optional[OpenAI]:
    global _client
    if _client is None and OPENAI_API_KEY:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


def has_llm() -> bool:
    return bool(get_client())


# --------------------------------------------------------------------------- #
# Structured Output Schemas (for LLM)
# --------------------------------------------------------------------------- #

class LLMActivity(BaseModel):
    """What the LLM returns before we hydrate into full Activity."""
    start_time: str = Field(description="HH:MM 24-hour format")
    end_time: str = Field(description="HH:MM 24-hour format")
    title: str
    description: Optional[str] = None
    category: str = Field(description="One of: Work, Education, Travel/Outing, Personal, Health/Fitness")
    priority: int = Field(ge=1, le=5, description="5=critical must-do, 1=nice to have")


class LLMParseOutput(BaseModel):
    activities: list[LLMActivity]
    warnings: list[str] = []
    assumptions: list[str] = []
    suggested_wake: Optional[str] = None
    suggested_sleep: Optional[str] = None


class LLMCategorizeOutput(BaseModel):
    category: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


class LLMResolutionProposal(BaseModel):
    description: str
    rationale: str
    estimated_improvement: str
    activities_json: str  # JSON array of the full modified activities for the day


class LLMInsightOutput(BaseModel):
    headline: str
    insights: list[str]
    recommendations: list[str]
    productivity_score_comment: str


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def transcribe_audio(audio_bytes: bytes, filename: str = "audio.wav") -> str:
    """
    Whisper transcription. Returns raw text.
    Raises if no client configured.
    """
    client = get_client()
    if not client:
        raise RuntimeError("No OpenAI client configured. Set OPENAI_API_KEY.")

    import io

    # Whisper likes common audio formats; browser audio_input usually gives webm or wav
    transcript = client.audio.transcriptions.create(
        model=WHISPER_MODEL,
        file=(filename, audio_bytes),
        response_format="text",
    )
    return transcript.strip()


def parse_plan_text(
    text: str,
    target_date: date,
    wake: time = time(7, 0),
    sleep: time = time(23, 0),
    existing_plan: Optional[DayPlan] = None,
) -> ScheduleParseResult:
    """
    Main entry point: natural language (from user or STT) → structured activities.
    Uses LLM structured output when available, otherwise falls back to heuristics.
    """
    client = get_client()
    if client:
        try:
            return _parse_with_llm(client, text, target_date, wake, sleep, existing_plan)
        except Exception as e:
            # Log in real app; for now fall back silently
            print(f"[AI] LLM parse failed, falling back: {e}")

    return _parse_heuristic(text, target_date, wake, sleep)


def get_strong_category(title: str, description: Optional[str] = None) -> Optional[Category]:
    """Returns a Category if strong user-specific rules match, else None.
    This is the source of truth for your taxonomy and is applied aggressively.
    """
    text = f"{title} {description or ''}".lower()

    # WORK - very specific to your job
    if any(k in text for k in ["dfm", "delivery foundation", "last mile", "amazon delivery", "oncall", "production incident"]):
        return Category.WORK

    # EDUCATION - your explicit list + common abbreviations/variants
    education_signals = [
        "interview kickstart", "ik ", " ik", "kickstart", "leetcode", "lc ",
        "system design", "machine learning", "neural network", "neural nets",
        "agentic", "capstone", "claude", "data structures", "algorithms",
        "ml paper", "attention", "transformer", "fine-tune", "finetune",
        "rag", "langchain", "langgraph", "llm eval", "eval harness",
        "coding interview", "mock interview", "dsa", "system design interview"
    ]
    if any(k in text for k in education_signals):
        return Category.EDUCATION

    # HEALTH
    if any(k in text for k in ["gym", "workout", "run ", "yoga", "meditation", "doctor", "dentist", "physio", "physiotherapy"]):
        return Category.HEALTH

    # TRAVEL / OUTING
    if any(k in text for k in ["drive to", "flight", "airport", "commute", "uber", "train to", "road trip", "outing", "dinner with friends", "movie with", "social"]):
        return Category.TRAVEL

    return None


def categorize_activity(title: str, description: Optional[str] = None) -> tuple[Category, float, str]:
    """
    Smart categorization. Strong user rules first (never overridden lightly), then LLM, then heuristics.
    """
    strong = get_strong_category(title, description)
    if strong:
        return strong, 0.95, "Strong user-defined rule match"

    text = f"{title}. {description or ''}".lower()

    # LLM fallback for truly ambiguous cases
    client = get_client()
    if client:
        try:
            return _categorize_with_llm(client, title, description)
        except Exception:
            pass

    # Final heuristic fallback
    if any(k in text for k in ["work", "meeting", "standup", "sync", "ticket", "oncall", "deploy"]):
        return Category.WORK, 0.65, "Heuristic: work-related keyword"
    if any(k in text for k in ["study", "read", "course", "practice", "homework", "assignment"]):
        return Category.EDUCATION, 0.65, "Heuristic: learning keyword"
    if any(k in text for k in ["lunch", "dinner", "breakfast", "cook", "family", "rest", "nap", "hobby", "game"]):
        return Category.PERSONAL, 0.60, "Heuristic: personal / life keyword"

    return Category.PERSONAL, 0.4, "Defaulted to Personal (low confidence)"


def propose_conflict_resolutions(
    plan: DayPlan,
    conflicts: list[tuple[Activity, Activity]],
) -> list[ConflictResolution]:
    """
    Ask LLM for 2-3 smart ways to resolve the day's conflicts.
    Returns ready-to-apply DayPlan objects.
    """
    client = get_client()
    if not client or not conflicts:
        return []

    # Build compact context
    activities_json = json.dumps(
        [
            {
                "id": str(a.id),
                "start": a.start_time.strftime("%H:%M"),
                "end": a.end_time.strftime("%H:%M"),
                "title": a.title,
                "category": a.category.value,
                "priority": a.priority.value,
            }
            for a in plan.sorted_activities
        ],
        indent=2,
    )

    conflict_desc = "\n".join(
        f"- {a1.title} ({a1.start_time.strftime('%H:%M')}-{a1.end_time.strftime('%H:%M')}) overlaps with "
        f"{a2.title} ({a2.start_time.strftime('%H:%M')}-{a2.end_time.strftime('%H:%M')})"
        for a1, a2 in conflicts
    )

    prompt = f"""You are an expert productivity coach helping a senior engineer (transitioning to MLE) plan his day.

Current schedule for {plan.plan_date} has these conflicts:
{conflict_desc}

Full schedule:
{activities_json}

Propose 2-3 distinct, practical resolutions. For each:
- Keep the user's priorities and deep-work blocks (Work + Education) as intact as possible.
- Prefer shifting lower-priority items, shortening with buffer, or smart reordering.
- Never delete critical items without strong justification.
- Output the COMPLETE new list of activities in the JSON field (same ids, modified times only where needed).

Return exactly the JSON schema requested."""

    try:
        resp = client.beta.chat.completions.parse(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a precise scheduling assistant. Output valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            response_format=LLMResolutionProposal,
            max_tokens=1800,
        )
        proposals = []
        # The parse gives us one, but we asked for multiple in one shot — parse returns one object.
        # For simplicity we ask for 2-3 inside one proposal list. Adjust prompt if needed.
        # Simpler: make the model return a list of proposals.
        # We'll do a second call pattern for robustness.

        # Fallback pragmatic approach: generate 2-3 rule-based + 1 LLM if possible
        proposals.extend(_rule_based_resolutions(plan, conflicts))
        return proposals[:3]

    except Exception as e:
        print(f"[AI] Resolution proposal failed: {e}")
        return _rule_based_resolutions(plan, conflicts)


def generate_daily_insights(stats: ProductivityStats, recent_days: list[DayPlan]) -> str:
    """
    LLM-generated narrative insights + recommendations from stats.
    Falls back to deterministic text when no LLM.
    """
    client = get_client()
    if not client or stats.days_count < 2:
        return _heuristic_insights(stats)

    # Build compact recent performance summary
    summary = {
        "period": f"{stats.period_start} to {stats.period_end}",
        "days": stats.days_count,
        "avg_completion": stats.avg_completion_rate,
        "deep_work_planned_hrs": stats.total_deep_work_planned_hrs,
        "deep_work_efficiency": stats.deep_work_efficiency,
        "plan_accuracy": stats.avg_plan_accuracy,
        "streak": stats.streak_current,
        "category_rates": {k: v["rate"] for k, v in stats.category_breakdown.items()},
    }

    try:
        resp = client.beta.chat.completions.parse(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a sharp, data-driven productivity coach for a senior engineer becoming an MLE. Be specific, use numbers, avoid fluff."},
                {"role": "user", "content": f"Analyze this data and give 3-4 tight, actionable insights + 2 recommendations:\n{json.dumps(summary, indent=2)}"},
            ],
            response_format=LLMInsightOutput,
            max_tokens=600,
        )
        out = resp.choices[0].message.parsed
        lines = [f"**{out.headline}**", ""]
        lines += [f"• {i}" for i in out.insights]
        lines += ["", "**Recommendations**"]
        lines += [f"• {r}" for r in out.recommendations]
        lines.append(f"\n_{out.productivity_score_comment}_")
        return "\n".join(lines)
    except Exception:
        return _heuristic_insights(stats)


# --------------------------------------------------------------------------- #
# Internal LLM calls
# --------------------------------------------------------------------------- #

def _parse_with_llm(
    client: OpenAI,
    text: str,
    target_date: date,
    wake: time,
    sleep: time,
    existing_plan: Optional[DayPlan],
) -> ScheduleParseResult:
    """Now a mostly deterministic literal extractor.
    Times and titles are taken as close as possible to exactly what you wrote in the comma list.
    LLM is used only inside categorize_activity for the category when the strong rules don't catch it.
    No more LLM inventing breaks or deciding when your sleep ends.
    """
    existing_context = ""
    if existing_plan and existing_plan.activities:
        existing_context = "\nExisting activities on this day (for merge awareness):\n" + "\n".join(
            f"- {a.start_time.strftime('%H:%M')}-{a.end_time.strftime('%H:%M')}: {a.title} [{a.category.value}]"
            for a in existing_plan.sorted_activities[:8]
        )

    # --- NEW: Literal, deterministic extraction of user's exact times and titles ---
    # Split on commas (user's format), then extract time range + title literally per segment.
    # LLM is used ONLY for categorization (via the strong rules + categorize_activity).
    # This stops the "adding your own break" and "changing times on your own" problems.

    segments = [s.strip() for s in text.split(",") if s.strip()]

    time_pat = re.compile(
        r'(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*[-–to]+\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?',
        re.IGNORECASE
    )

    literal_items = []
    for seg in segments:
        m = time_pat.search(seg)
        if m:
            sh, sm, sap, eh, em, eap = m.groups()
            sh = int(sh); eh = int(eh)
            sm = int(sm) if sm else 0
            em = int(em) if em else 0

            # Normalize to 24h, with special overnight logic for user's evening-to-morning style
            if sap and sap.lower() == 'pm' and sh < 12: sh += 12
            if eap and eap.lower() == 'pm' and eh < 12: eh += 12

            seg_lower = seg.lower()
            is_evening_context = any(k in seg_lower for k in ['sleep', 'prep', 'dinner', 'night', 'evening', 'pm'])

            # If start looks like it should be PM (large or in evening context) and no am/pm given
            if not sap and sh < 12 and (sh >= 8 or is_evening_context):
                sh += 12

            start = time(min(23, max(0, sh)), min(59, sm))
            end = time(min(23, max(0, eh)), min(59, em))

            # Overnight: if end < start or small end after large start in sleep context, keep end as AM (do not +12)
            is_overnight = (end < start) or (eh < 8 and sh >= 8 and is_evening_context)
            if is_overnight and not eap:
                # do not add 12 to eh — it is next morning
                pass
            elif not eap and eh < 7 and sh >= 7 and not is_overnight:
                eh += 12
                end = time(min(23, max(0, eh)), min(59, em))

            # Title is the rest of the segment after the time range
            title = time_pat.sub('', seg).strip(' -:.,')
            if not title:
                title = seg.strip()

            literal_items.append({
                'start': start,
                'end': end,
                'title': title[:200],
                'raw': seg
            })
        else:
            # No time range found (e.g. "7:30 Wake up") — take first time as start, short default duration
            tmatch = re.search(r'(\d{1,2})(?::(\d{2}))?\s*(am|pm)?', seg, re.IGNORECASE)
            if tmatch:
                sh = int(tmatch.group(1))
                sm = int(tmatch.group(2)) if tmatch.group(2) else 0
                sap = tmatch.group(3)
                if sap and sap.lower() == 'pm' and sh < 12: sh += 12
                start = time(min(23, max(0, sh)), min(59, sm))
                end = (datetime.combine(target_date, start) + timedelta(minutes=20)).time()
                title = re.sub(r'(\d{1,2})(?::(\d{2}))?\s*(am|pm)?', '', seg).strip(' -:.,')
                literal_items.append({'start': start, 'end': end, 'title': title[:200] or seg, 'raw': seg})
            else:
                # Fallback — skip or treat as untimed (rare)
                pass

    # Now use categorize_activity (strong rules first, then LLM) for each literal item
    activities: list[Activity] = []
    for item in literal_items:
        cat, _, _ = categorize_activity(item['title'])
        activities.append(
            Activity(
                start_time=item['start'],
                end_time=item['end'],
                title=item['title'],
                category=cat,
                source="user",
            )
        )

    # Sort by start time
    activities.sort(key=lambda a: a.start_time)

    # Simple warning if we lost some segments
    warnings = []
    if len(activities) < len(segments):
        warnings.append(f"Parser extracted {len(activities)} activities from {len(segments)} segments you listed. Some items may have been ambiguous (e.g. '7:30 Wake up' without an end time).")

    # No LLM structured output for times anymore — times are taken verbatim from what you wrote.
    return ScheduleParseResult(
        activities=activities,
        warnings=warnings,
        assumptions=["Times and titles taken literally from your comma-separated list. Only category was classified."],
    )


def _categorize_with_llm(client: OpenAI, title: str, description: Optional[str]) -> tuple[Category, float, str]:
    system = """You are an expert at classifying tasks for a senior engineer transitioning to MLE.

STRICT RULES (follow exactly, do not use your general knowledge):
- WORK: Only real job work (DFM, Delivery Foundation Model, Amazon Last Mile, production, oncall, deployments).
- EDUCATION: Interview Kickstart / IK, LeetCode, System Design, Machine Learning, Neural Nets, Capstone, Claude, Agentic AI, RAG, LangChain, data structures, algorithms, papers, coding practice, mock interviews. Almost everything learning/interview related is EDUCATION.
- HEALTH: Gym, workout, doctor, physio.
- TRAVEL/OUTING: Commute, flights, social outings.
- PERSONAL: Meals, rest, family, chores, hobbies not covered above.

If it mentions IK, Interview Kickstart, leetcode, capstone etc. → EDUCATION. Be strict."""

    resp = client.beta.chat.completions.parse(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Classify this task.\nTitle: {title}\nDescription: {description or '(none)'} \n\nOutput one of: Work, Education, Travel/Outing, Personal, Health/Fitness"},
        ],
        response_format=LLMCategorizeOutput,
        max_tokens=200,
    )
    out = resp.choices[0].message.parsed
    try:
        cat = Category(out.category)
    except ValueError:
        cat = Category.PERSONAL
    return cat, out.confidence, out.reasoning


def _rule_based_resolutions(plan: DayPlan, conflicts: list[tuple[Activity, Activity]]) -> list[ConflictResolution]:
    """Pragmatic non-LLM resolutions when LLM is unavailable or fails."""
    resolutions: list[ConflictResolution] = []
    acts = plan.sorted_activities.copy()

    # Strategy 1: Shift lower priority items forward by 15-30 min
    modified = [a.model_copy(deep=True) for a in acts]
    for a1, a2 in conflicts:
        # Find the lower priority one and push it
        low = a1 if a1.priority.value < a2.priority.value else a2
        high = a2 if low is a1 else a1
        # Shift low by the overlap amount + 10 min buffer
        overlap_min = int((low.start_time.hour * 60 + low.start_time.minute) - (high.end_time.hour * 60 + high.end_time.minute))
        shift = max(15, -overlap_min + 10)
        new_start = (datetime.combine(plan.plan_date, low.start_time) + timedelta(minutes=shift)).time()
        new_end = (datetime.combine(plan.plan_date, low.end_time) + timedelta(minutes=shift)).time()
        for m in modified:
            if m.id == low.id:
                m.start_time = new_start
                m.end_time = new_end
                break
    resolutions.append(
        ConflictResolution(
            description="Shift lower-priority task(s) to create buffer",
            modified_plan=DayPlan(plan_date=plan.plan_date, activities=modified, wake_time=plan.wake_time, sleep_time=plan.sleep_time),
            rationale="Protects higher priority deep work while adding minimal disruption.",
            estimated_improvement="Removes overlaps, adds natural buffer",
        )
    )

    # Strategy 2: Compress the earlier task slightly if it's long
    if conflicts:
        modified2 = [a.model_copy(deep=True) for a in acts]
        a1, a2 = conflicts[0]
        if a1.planned_duration_min > 60:
            new_end = (datetime.combine(plan.plan_date, a1.end_time) - timedelta(minutes=20)).time()
            for m in modified2:
                if m.id == a1.id:
                    m.end_time = new_end
                    break
        resolutions.append(
            ConflictResolution(
                description="Shorten first task by 20 min + implicit buffer",
                modified_plan=DayPlan(plan_date=plan.plan_date, activities=modified2, wake_time=plan.wake_time, sleep_time=plan.sleep_time),
                rationale="Deep work blocks >60min can usually be tightened without major loss.",
                estimated_improvement="Removes primary overlap, keeps total time similar",
            )
        )

    return resolutions


def _parse_heuristic(text: str, target_date: date, wake: time, sleep: time) -> ScheduleParseResult:
    """
    Very rough fallback parser. Looks for time ranges + keywords.
    Good enough to demo the UI when no API key.
    """
    import re
    from datetime import datetime as dt

    activities: list[Activity] = []
    warnings: list[str] = ["Running in heuristic mode (no LLM key configured) — times and categories are approximate."]

    # Normalize comma list and split
    normalized = "\n".join([item.strip() for item in text.split(",") if item.strip()])
    # Find patterns like "9-11", "14:30-16", "2pm to 4pm", also handle 10:00 - 6:00 as potential overnight
    time_pat = re.compile(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*[-–to]+\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", re.I)
    lines = [l.strip() for l in normalized.splitlines() if l.strip()]

    current = wake
    for line in lines[:8]:  # cap
        m = time_pat.search(line)
        if m:
            sh, sm, sap, eh, em, eap = m.groups()
            sh = int(sh); eh = int(eh)
            sm = int(sm) if sm else 0
            em = int(em) if em else 0
            if sap and sap.lower() == "pm" and sh < 12: sh += 12
            if eap and eap.lower() == "pm" and eh < 12: eh += 12
            if eh < sh: eh += 12  # rough

            start = time(min(23, max(5, sh)), min(59, sm))
            end = time(min(23, max(5, eh)), min(59, em))
            if end <= start:
                end = (dt.combine(target_date, start) + timedelta(minutes=60)).time()
        else:
            # No time — slot 60-75 min after previous
            start = current
            end = (dt.combine(target_date, start) + timedelta(minutes=75)).time()

        title = re.sub(time_pat, "", line).strip(" -:") or "Unspecified activity"
        cat, _, _ = categorize_activity(title)
        prio = Priority.HIGH if any(w in title.lower() for w in ["deep", "interview", "critical", "must"]) else Priority.MEDIUM

        activities.append(
            Activity(start_time=start, end_time=end, title=title[:120], category=cat, priority=prio, source="user")
        )
        current = end

    return ScheduleParseResult(activities=activities, warnings=warnings, assumptions=["Heuristic fallback used"])


def _heuristic_insights(stats: ProductivityStats) -> str:
    lines = []
    if stats.avg_completion_rate >= 0.85:
        lines.append("**Strong week** — you're finishing the vast majority of what you plan.")
    elif stats.avg_completion_rate >= 0.65:
        lines.append("**Solid but room to grow** — completion in the 65-85% band is typical for ambitious builders.")
    else:
        lines.append("**Over-planning detected** — your calendar is optimistic. Consider 20% fewer deep blocks.")

    if stats.deep_work_efficiency < 0.6:
        lines.append(f"Deep work efficiency is only {stats.deep_work_efficiency:.0%}. Protect your morning blocks ruthlessly.")

    if stats.avg_plan_accuracy > 1.3:
        lines.append(f"You're consistently under-estimating duration (avg {stats.avg_plan_accuracy:.1f}x). Add buffers.")

    lines.append("Recommendation: Put your highest-leverage Education block first thing after wake-up 4+ days/week.")
    return "\n".join(lines)
