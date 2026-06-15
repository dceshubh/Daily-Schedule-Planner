"""
Daily Schedule Planner — Streamlit App
The main (and only) UI entrypoint. Everything else lives under core/.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os
from datetime import date, datetime, time, timedelta
from uuid import UUID

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from core import ai, db, models, scheduler
from core.models import Activity, Category, DayPlan, Priority, Status

# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #

load_dotenv()
st.set_page_config(
    page_title="Daily Schedule Planner",
    page_icon="📅",
    layout="wide",
    initial_sidebar_state="expanded",
)

# High-contrast, clean, professional UI (works in default light Streamlit theme)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap');

    .stApp {
        font-family: 'Inter', system_ui, sans-serif;
    }

    h1, h2, h3, .section-header {
        font-family: 'Space Grotesk', 'Inter', sans-serif;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #0f172a !important;   /* Very dark for excellent readability */
    }

    /* Fix low-contrast labels and placeholders */
    .stMarkdown, label, .stTextInput label, .stTextArea label, .stSelectbox label {
        color: #1e293b !important;
        font-weight: 600;
    }

    /* Make the big input text area much more readable */
    .stTextArea textarea {
        background-color: #f8fafc !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 12px;
        font-size: 0.95rem;
    }
    .stTextArea textarea::placeholder {
        color: #64748b !important;
        opacity: 0.9;
    }

    /* Strong, readable section headers */
    .section-header {
        font-size: 1.15rem !important;
        color: #0f172a !important;
        margin: 18px 0 10px;
        font-weight: 700;
    }

    /* Force good contrast on all light gray headers */
    .stMarkdown h3 {
        color: #0f172a !important;
        font-weight: 700 !important;
    }

    /* Make the bottom "Edit" button visible */
    button[kind="secondary"] {
        color: #334155 !important;
    }

    /* === Plan Ahead Section - Clean & readable in light mode === */
    .plan-ahead-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 20px;
        padding: 24px 28px;
        margin: 12px 0 20px;
        box-shadow: 0 4px 12px -2px rgba(15, 23, 42, 0.08);
    }

    .plan-ahead-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 6px;
    }

    .plan-ahead-subtitle {
        color: #475569;
        font-size: 0.95rem;
        margin-bottom: 18px;
    }

    .future-day-pill {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        transition: all 0.2s ease;
    }
    .future-day-pill:hover {
        border-color: #6366f1;
        box-shadow: 0 4px 12px -2px rgba(99, 102, 241, 0.15);
    }
    .future-day-pill .day-label {
        color: #0f172a;
        font-weight: 600;
    }
    .future-day-pill .day-date {
        color: #64748b;
    }
    .future-day-pill .day-status {
        color: #334155;
    }

    /* === Clean, high-contrast Activity Cards (light mode) === */
    .stContainer {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 16px !important;
        padding: 16px 20px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        transition: all 0.15s ease;
    }
    .stContainer:hover {
        border-color: #cbd5e1 !important;
        box-shadow: 0 6px 16px -4px rgba(15, 23, 42, 0.1);
    }

    .category-badge {
        display: inline-block;
        padding: 3px 11px;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.6px;
        text-transform: uppercase;
    }
    .cat-work { background: #312e81; color: #c7d2fe; }
    .cat-education { background: #064e3b; color: #a7f3d0; }
    .cat-travel { background: #78350f; color: #fed7aa; }
    .cat-personal { background: #581c87; color: #e9d5ff; }
    .cat-health { background: #831843; color: #fda4af; }

    .time-pill {
        background: #272b38;
        color: #94a3b8;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-variant-numeric: tabular-nums;
        font-weight: 600;
    }

    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #e2e8f0;
        margin: 16px 0 10px;
        letter-spacing: -0.3px;
    }

    .kpi-chip {
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 12px 16px;
        text-align: center;
    }
    .kpi-chip .metric-value {
        color: #0f172a;
        font-weight: 700;
    }
    .kpi-chip .metric-label {
        color: #475569;
        font-size: 0.72rem;
    }

    /* Nicer buttons - less aggressive red, better contrast */
    .stButton>button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        transform: translateY(-1px);
    }

    /* Make the main Generate button nicer (not screaming red) */
    button[kind="primary"] {
        background-color: #6366f1 !important;
        color: white !important;
        border: none !important;
    }
    button[kind="primary"]:hover {
        background-color: #4f46e5 !important;
    }

    .stSelectbox, .stTextInput, .stTextArea {
        border-radius: 12px;
    }

    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #f1f5f9;
        line-height: 1;
    }
    .metric-label {
        font-size: 0.72rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-top: 2px;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Session State Helpers
# --------------------------------------------------------------------------- #

def init_session():
    if "current_date" not in st.session_state:
        st.session_state.current_date = date.today()  # default: today
    if "plan" not in st.session_state:
        st.session_state.plan = db.get_day_plan(st.session_state.current_date)
    if "last_audio_text" not in st.session_state:
        st.session_state.last_audio_text = ""
    if "focus_timer" not in st.session_state:
        st.session_state.focus_timer = {"active": False, "activity_id": None, "end_ts": None, "name": ""}
    if "show_reschedule" not in st.session_state:
        st.session_state.show_reschedule = None  # holds (activity_id, remaining_pct)
    if "to_delete" not in st.session_state:
        st.session_state.to_delete = None
    if "editing_activity_id" not in st.session_state:
        st.session_state.editing_activity_id = None

    # Seed sample data on very first run
    if not hasattr(st.session_state, "_seeded"):
        db.seed_sample_data()
        st.session_state._seeded = True


def load_plan_for_date(d: date):
    """Safely switch the current working day. Clears transient input state to prevent cross-day contamination."""
    st.session_state.current_date = d
    st.session_state.plan = db.get_day_plan(d)
    st.session_state.show_reschedule = None
    st.session_state.editing_activity_id = None
    st.session_state.to_delete = None

    # Critical: clear voice + text input state so it doesn't bleed from another day
    st.session_state.voice_plan_text = ""
    st.session_state.audio_processed = False
    st.session_state.last_audio_text = ""

    # Force the input widgets to reinitialize fresh for the new day
    if "plan_text_input" in st.session_state:
        st.session_state.plan_text_input = ""
    if "input_mode" in st.session_state:
        # keep the mode preference, but we can leave it
        pass


def save_current_plan():
    db.save_day_plan(st.session_state.plan)
    # refresh from db to get clean state
    st.session_state.plan = db.get_day_plan(st.session_state.current_date)


# --------------------------------------------------------------------------- #
# Category Colors & Rendering Helpers
# --------------------------------------------------------------------------- #

CAT_CLASS = {
    Category.WORK: "cat-work",
    Category.EDUCATION: "cat-education",
    Category.TRAVEL: "cat-travel",
    Category.PERSONAL: "cat-personal",
    Category.HEALTH: "cat-health",
}

CAT_EMOJI = {
    Category.WORK: "💼",
    Category.EDUCATION: "📚",
    Category.TRAVEL: "🚗",
    Category.PERSONAL: "🏠",
    Category.HEALTH: "💪",
}

STATUS_LABEL = {
    Status.PENDING: ("Pending", "status-pending"),
    Status.IN_PROGRESS: ("In Progress", "status-progress"),
    Status.PARTIAL: ("Partial", "status-partial"),
    Status.DONE: ("Done", "status-done"),
    Status.SKIPPED: ("Skipped", "status-skipped"),
}


# (Old badge/status helpers removed — cards are now rendered with native Streamlit + small safe HTML pills for reliability)


# --------------------------------------------------------------------------- #
# UI: Sidebar Navigation & Date Picker
# --------------------------------------------------------------------------- #

def sidebar():
    st.sidebar.title("📅 Daily Planner")
    st.sidebar.caption("Voice • Intelligence • Clarity")

    # Date navigation
    st.sidebar.markdown("### Select Day")
    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("← Yesterday", use_container_width=True):
            load_plan_for_date(st.session_state.current_date - timedelta(days=1))
            st.rerun()
    with col2:
        if st.button("Tomorrow →", use_container_width=True):
            load_plan_for_date(st.session_state.current_date + timedelta(days=1))
            st.rerun()

    picked = st.sidebar.date_input(
        "Jump to date",
        value=st.session_state.current_date,
        key="date_picker",
    )
    # Only react if the user actually changed the picker (avoid fighting with programmatic loads)
    if "last_picked_date" not in st.session_state:
        st.session_state.last_picked_date = st.session_state.current_date

    if picked != st.session_state.last_picked_date:
        st.session_state.last_picked_date = picked
        if picked != st.session_state.current_date:
            load_plan_for_date(picked)
            st.rerun()

    st.sidebar.divider()

    # Quick actions
    st.sidebar.markdown("### Quick Actions")
    if st.sidebar.button("🔄 Reload from DB", use_container_width=True):
        st.session_state.plan = db.get_day_plan(st.session_state.current_date)
        st.rerun()

    if st.sidebar.button("🌱 Seed Sample Data", use_container_width=True):
        db.seed_sample_data(force=True)
        st.session_state.plan = db.get_day_plan(st.session_state.current_date)
        st.rerun()

    st.sidebar.divider()
    st.sidebar.markdown("### LLM Status")
    if ai.has_llm():
        st.sidebar.success("OpenAI connected — full intelligence mode")
    else:
        st.sidebar.warning("No OPENAI_API_KEY — heuristic fallback only")

    st.sidebar.caption("v0.9 • Built for MLE transition")


# --------------------------------------------------------------------------- #
# Main Header
# --------------------------------------------------------------------------- #

def header():
    d = st.session_state.current_date
    is_tomorrow = d == date.today() + timedelta(days=1)
    is_today = d == date.today()

    title = "Tomorrow's Plan" if is_tomorrow else ("Today" if is_today else d.strftime("%A, %b %d"))
    st.title(title)

    # More attractive meta line
    blocks = len(st.session_state.plan.activities)
    hours = st.session_state.plan.total_planned_min // 60
    mins = st.session_state.plan.total_planned_min % 60
    st.caption(f"**{d.strftime('%B %d, %Y')}**  •  {blocks} blocks  •  {hours}h {mins}m planned") 

    # Day progress bar (visual only)
    progress = min(1.0, st.session_state.plan.completion_rate)
    st.progress(progress, text=f"Day completion: {progress*100:.0f}%")

    if st.session_state.plan.has_conflicts():
        st.markdown(
            '<div class="conflict-banner">⚠️ <strong>Conflicts detected</strong> — review the timeline below and resolve before the day starts.</div>',
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------- #
# Beautiful Plan Ahead Section (Tomorrow + Future)
# --------------------------------------------------------------------------- #

def plan_ahead_section():
    st.markdown("### 🚀 Plan Ahead")

    today = date.today()
    tomorrow = today + timedelta(days=1)
    day_after = today + timedelta(days=2)

    # Main attractive planning card
    with st.container():
        st.markdown("""
        <div class="plan-ahead-card">
            <div class="plan-ahead-title">Ready to build your future days?</div>
            <div class="plan-ahead-subtitle">Voice or type your plans for tomorrow and beyond — the same intelligent engine will handle conflicts, categorization, and smart scheduling.</div>
        </div>
        """, unsafe_allow_html=True)

        # Action buttons row
        col1, col2, col3 = st.columns([1.6, 1.4, 1.6])

        with col1:
            if st.button("📅  Plan Tomorrow", type="primary", use_container_width=True, key="plan_tomorrow_btn"):
                load_plan_for_date(tomorrow)
                st.toast("Switched to Tomorrow", icon="📅")
                st.rerun()

        with col2:
            target_date = st.date_input(
                "Or pick any day",
                value=tomorrow,
                min_value=today,
                key="plan_ahead_date",
                label_visibility="collapsed"
            )
            if st.button("Go plan this day →", use_container_width=True, key="plan_specific_btn"):
                if target_date != st.session_state.current_date:
                    load_plan_for_date(target_date)
                    st.rerun()

        with col3:
            if st.button("📋  Duplicate Today → Tomorrow", use_container_width=True, key="duplicate_to_tomorrow"):
                current_plan = st.session_state.plan
                tom_plan = db.get_day_plan(tomorrow)
                # Copy activities (reset status)
                tom_plan.activities = []
                for a in current_plan.sorted_activities:
                    new_a = a.model_copy(deep=True)
                    new_a.status = Status.PENDING
                    new_a.completion_pct = 0
                    new_a.actual_duration_min = None
                    new_a.actual_start = None
                    new_a.source = "carried_over"
                    tom_plan.activities.append(new_a)
                db.save_day_plan(tom_plan)
                st.toast(f"Copied structure to {tomorrow}", icon="📋")
                load_plan_for_date(tomorrow)
                st.rerun()

    # Mini upcoming days preview
    st.markdown("**Quick peek at upcoming days**")
    up_cols = st.columns(3)

    for i, (label, target) in enumerate([
        ("Tomorrow", tomorrow),
        ("Day after", day_after),
        ("+3 days", today + timedelta(days=3))
    ]):
        with up_cols[i]:
            p = db.get_day_plan(target)
            block_count = len(p.activities)
            status = "🟢 Planned" if block_count > 0 else "⚪ Not planned yet"
            st.markdown(
                f"""
                <div class="future-day-pill">
                    <div class="day-label" style="font-weight:600; font-size:0.95rem;">{label}</div>
                    <div class="day-date" style="font-size:0.8rem; margin:4px 0;">{target.strftime('%b %d')}</div>
                    <div class="day-status" style="font-size:0.85rem;">{block_count} blocks • {status}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            if st.button("Open", key=f"open_future_{i}", use_container_width=True):
                load_plan_for_date(target)
                st.rerun()


# --------------------------------------------------------------------------- #
# Input Section: Text + Voice
# --------------------------------------------------------------------------- #

def input_section():
    d = st.session_state.current_date
    is_today = d == date.today()
    is_tomorrow = d == date.today() + timedelta(days=1)

    if is_tomorrow:
        header_text = "✍️ Add or Update Tomorrow's Schedule"
    elif is_today:
        header_text = "✍️ Add or Update Today's Schedule"
    else:
        header_text = f"✍️ Add or Update Schedule for {d.strftime('%b %d')}"

    st.markdown(f'<div class="section-header">{header_text}</div>', unsafe_allow_html=True)

    mode = st.radio(
        "Input method",
        ["Text", "Voice"],
        horizontal=True,
        label_visibility="collapsed",
        key="input_mode",
    )

    # We will always compute the "current plan text the user wants to submit"
    # from the visible widget. This fixes the "says type something" bug.

    if mode == "Text":
        plan_text = st.text_area(
            "Describe your day in natural language",
            height=110,
            placeholder="9-11 deep DFM model work, 11:15 90min Interview Kickstart LeetCode + review, lunch 12:30, 2-4 capstone feature store, 6pm gym, read one chapter of Designing ML Systems in evening...",
            key="plan_text_input",
        )
    else:
        # VOICE MODE - guarded, no rerun loop
        st.caption("🎙️ Click the microphone, speak naturally (include times if you know them), then click the red stop button.")

        audio = st.audio_input("Record your plan (click stop when finished)", key="voice_input")

        if "voice_plan_text" not in st.session_state:
            st.session_state.voice_plan_text = ""
        if "audio_processed" not in st.session_state:
            st.session_state.audio_processed = False

        if audio and not st.session_state.audio_processed:
            with st.spinner("Transcribing with Whisper..."):
                try:
                    transcribed = ai.transcribe_audio(audio.getvalue(), "plan.webm")
                    st.session_state.voice_plan_text = transcribed
                    st.session_state.audio_processed = True
                    st.success("✅ Transcription complete. Edit below if needed.")
                except Exception as e:
                    st.error(f"Transcription failed: {e}")

        if not audio:
            st.session_state.audio_processed = False

        plan_text = st.text_area(
            "Your plan (from voice or edit here)",
            key="voice_plan_text",
            height=100,
            placeholder="Transcribed text appears here after you stop recording...",
        )

    col_a, col_b, col_c = st.columns([1, 1, 1])
    with col_a:
        merge_mode = st.selectbox(
            "If plan exists for this day",
            ["Intelligent merge (recommended)", "Replace entire day", "Append as new blocks"],
            index=0,
            key="merge_mode",
        )
    with col_b:
        if st.button("✨ Generate / Update Schedule", type="primary", use_container_width=True):
            # Read from the widget return value first, then fall back to session_state (more reliable)
            text_to_use = (plan_text or "").strip() or st.session_state.get("voice_plan_text", "").strip()

            if not text_to_use:
                st.warning("Please record something and click the red stop button, or type in the box above.")
                return

            # Extra safety: refuse to generate if the loaded plan doesn't match the selected date
            if st.session_state.plan.plan_date != st.session_state.current_date:
                st.error("Cannot generate: the current plan is out of sync with the selected date. Please reload the page or click 'Reload from DB' in the sidebar.")
                return

            _handle_generate(text_to_use, merge_mode)
            st.rerun()
    with col_c:
        if st.button("🧠 Auto-slot with AI (no text)", use_container_width=True):
            _auto_slot_empty_day()
            st.rerun()

    if not ai.has_llm():
        st.caption("⚠️ Running in **heuristic mode** (no OPENAI_API_KEY). Strong rules still apply for classification.")


def _handle_generate(raw_text: str, merge_label: str):
    # Safety guard: ensure we are generating against the correct day's plan
    expected_date = st.session_state.current_date
    current_plan = st.session_state.plan

    if current_plan.plan_date != expected_date:
        # Desync happened — reload the correct plan before doing anything destructive
        st.session_state.plan = db.get_day_plan(expected_date)
        current_plan = st.session_state.plan
        st.warning(f"Date desync detected and corrected. Now working on {expected_date}.")

    plan = current_plan
    mode = "intelligent"
    if "Replace" in merge_label:
        mode = "replace"
    elif "Append" in merge_label:
        mode = "append"

    with st.spinner("Parsing with LLM..." if ai.has_llm() else "Parsing heuristically..."):
        parsed = ai.parse_plan_text(
            raw_text,
            plan.plan_date,
            wake=plan.wake_time,
            sleep=plan.sleep_time,
            existing_plan=plan if mode != "replace" else None,
        )

    if not parsed.activities:
        st.error("Could not extract any activities. Try being more specific with times or activity names.")
        return

    # Merge (for "replace" mode this basically takes the parsed list as-is)
    merged, warnings = scheduler.merge_plans(plan, parsed.activities, mode=mode)

    # Only fix truly broken (end <= start) cases. Do NOT auto-adjust or re-slot times the user explicitly provided.
    for a in merged.activities:
        if a.start_time >= a.end_time:
            from datetime import datetime as dt, timedelta as td
            a.end_time = (dt.combine(merged.plan_date, a.start_time) + td(minutes=30)).time()

    st.session_state.plan = merged

    if warnings:
        for w in warnings:
            st.info(w)

    # Conflict detection + proposals
    conflicts = scheduler.detect_conflicts(merged)
    if conflicts:
        st.warning(f"Detected {len(conflicts)} overlap(s). See resolution options below or edit manually.")
        st.session_state._pending_conflicts = conflicts
    else:
        st.session_state._pending_conflicts = []

    save_current_plan()


def _auto_slot_empty_day():
    plan = st.session_state.plan
    if not plan.activities:
        st.warning("Add some activities first (even without times), then use auto-slot.")
        return
    slotted = scheduler.auto_slot_activities(
        plan.activities, plan.plan_date, plan.wake_time, plan.sleep_time
    )
    plan.activities = slotted
    save_current_plan()
    st.success("Activities intelligently slotted with buffers and lunch protection.")


# --------------------------------------------------------------------------- #
# Interactive Timeline / Cards
# --------------------------------------------------------------------------- #

def timeline_section():
    # Process any pending delete from previous render (robust pattern for dynamic lists)
    if st.session_state.to_delete:
        st.session_state.plan.remove_activity(st.session_state.to_delete)
        save_current_plan()
        st.session_state.to_delete = None
        st.rerun()

    plan = st.session_state.plan

    # === Aggressive auto-correction of categories on every view ===
    # This ensures "Interview Kickstart", "IK", "Capstone" etc. are *always* Education
    corrected = False
    for a in plan.activities:
        strong = ai.get_strong_category(a.title, a.description)
        if strong and strong != a.category:
            a.category = strong
            corrected = True
    if corrected:
        save_current_plan()

    if not plan.activities:
        st.info("No activities yet for this day. Use the input box above to generate a schedule.")
        return

    st.markdown('<div class="section-header">Your Day at a Glance</div>', unsafe_allow_html=True)

    # Optional: AI optimize button
    c1, c2, c3 = st.columns([2.5, 1.5, 1])
    with c2:
        if st.button("🧠 Optimize Schedule with AI", use_container_width=True):
            _optimize_with_ai()
            st.rerun()
    with c3:
        if st.button("🔁 Re-apply strong rules", use_container_width=True, help="Force re-classify all items using your Interview Kickstart / IK = Education rules etc."):
            plan = st.session_state.plan
            changed = False
            for a in plan.activities:
                strong = ai.get_strong_category(a.title, a.description)
                if strong and strong != a.category:
                    a.category = strong
                    changed = True
            if changed:
                save_current_plan()
                st.rerun()
            else:
                st.toast("No changes needed - rules already match")

    acts = plan.sorted_activities

    for idx, act in enumerate(acts):
        _render_activity_card(act, idx, plan)

    # === Edit Dialog (always evaluated, outside the card loop) ===
    if st.session_state.get("editing_activity_id"):
        @st.dialog("Edit Activity", width="large")
        def _edit_dialog():
            act_id = st.session_state.editing_activity_id
            activity = next((a for a in st.session_state.plan.activities if str(a.id) == act_id), None)

            if not activity:
                st.error("Activity not found")
                if st.button("Close"):
                    st.session_state.editing_activity_id = None
                    st.rerun()
                return

            with st.form("edit_form"):
                new_title = st.text_input("Title", value=activity.title)
                c1, c2 = st.columns(2)
                with c1:
                    new_start = st.time_input("Start", value=activity.start_time)
                with c2:
                    new_end = st.time_input("End", value=activity.end_time)

                new_cat = st.selectbox("Category", [c.value for c in Category], index=list(Category).index(activity.category))
                new_prio = st.select_slider("Priority", options=[1,2,3,4,5], value=activity.priority.value)
                new_notes = st.text_area("Notes", value=activity.notes or "", height=80)

                col_save, col_cancel = st.columns(2)
                with col_save:
                    if st.form_submit_button("Save Changes", type="primary", use_container_width=True):
                        activity.title = new_title
                        activity.start_time = new_start
                        activity.end_time = new_end
                        activity.category = Category(new_cat)
                        activity.priority = Priority(new_prio)
                        activity.notes = new_notes or None

                        # Force correct classification even on manual edit
                        strong = ai.get_strong_category(new_title)
                        if strong:
                            activity.category = strong

                        save_current_plan()
                        st.session_state.editing_activity_id = None
                        st.rerun()
                with col_cancel:
                    if st.form_submit_button("Cancel", use_container_width=True):
                        st.session_state.editing_activity_id = None
                        st.rerun()

        _edit_dialog()


def _render_activity_card(act: Activity, idx: int, plan: DayPlan):
    """Render one activity as a clean card using native Streamlit elements (no giant HTML blobs).
    This completely eliminates the "raw HTML tags visible" problem.
    """
    # Color mapping for category pills (using markdown + emoji for reliability)
    cat_colors = {
        Category.WORK: ("#312e81", "#c7d2fe", "💼"),
        Category.EDUCATION: ("#064e3b", "#a7f3d0", "📚"),
        Category.TRAVEL: ("#78350f", "#fed7aa", "🚗"),
        Category.PERSONAL: ("#581c87", "#e9d5ff", "🏠"),
        Category.HEALTH: ("#831843", "#fda4af", "💪"),
    }
    bg, fg, emoji = cat_colors.get(act.category, ("#272b38", "#e2e8f0", "•"))

    # Status styling
    status_colors = {
        Status.DONE: ("#166534", "#4ade80", "✅ Done"),
        Status.PARTIAL: ("#854d0e", "#fbbf24", f"🟡 Partial ({act.completion_pct}%)"),
        Status.IN_PROGRESS: ("#1e40af", "#60a5fa", "▶ In Progress"),
        Status.SKIPPED: ("#7f1d1d", "#f87171", "❌ Skipped"),
        Status.PENDING: ("#334155", "#94a3b8", "⏳ Pending"),
    }
    s_bg, s_fg, status_label = status_colors.get(act.status, ("#334155", "#94a3b8", "Pending"))

    time_str = f"{act.start_time.strftime('%H:%M')} — {act.end_time.strftime('%H:%M')}"
    dur = act.planned_duration_min

    # Main card container (border + padding gives the "card" feel reliably)
    with st.container(border=True):
        # Top row: time + duration + category pill
        top = st.columns([0.38, 0.22, 0.40])
        with top[0]:
            st.markdown(f"**{time_str}**  ·  `{dur} min`")
        with top[1]:
            # Colored category pill using small safe HTML (very reliable)
            st.markdown(
                f'<span style="background:{bg}; color:{fg}; padding:2px 9px; border-radius:999px; font-size:0.72rem; font-weight:600;">{emoji} {act.category.value}</span>',
                unsafe_allow_html=True,
            )
        with top[2]:
            # Status pill
            st.markdown(
                f'<span style="background:{s_bg}; color:{s_fg}; padding:2px 9px; border-radius:999px; font-size:0.72rem; font-weight:600;">{status_label}</span>',
                unsafe_allow_html=True,
            )

        # Title
        st.markdown(f"**{act.title}**", unsafe_allow_html=False)
        if act.description:
            st.caption(act.description)

        # Reality info
        if act.actual_duration_min:
            st.caption(f"Actual time logged: {act.actual_duration_min} min")

        # Action row
        btn_cols = st.columns([1, 1, 1, 1, 1.2])
        with btn_cols[0]:
            if act.status != Status.DONE:
                if st.button("✅ Done", key=f"done_{act.id}", use_container_width=True):
                    act.mark_done()
                    act.actual_duration_min = act.planned_duration_min
                    save_current_plan()
                    st.rerun()
        with btn_cols[1]:
            if st.button("🟡 Partial", key=f"partial_{act.id}", use_container_width=True):
                st.session_state.show_reschedule = (act.id, 60)
                st.rerun()
        with btn_cols[2]:
            if st.button("❌ Not Done", key=f"notdone_{act.id}", use_container_width=True):
                st.session_state.show_reschedule = (act.id, 0)
                st.rerun()
        with btn_cols[3]:
            if st.button("▶ Focus", key=f"focus_{act.id}", use_container_width=True):
                _start_focus_timer(act)
        with btn_cols[4]:
            if st.button("🗑 Delete", key=f"del_{act.id}", use_container_width=True):
                st.session_state.to_delete = act.id
                st.rerun()

        if st.button("✏️ Edit", key=f"edit_btn_{act.id}", use_container_width=True):
            st.session_state.editing_activity_id = str(act.id)
            st.rerun()


def _optimize_with_ai():
    plan = st.session_state.plan
    if not ai.has_llm():
        st.warning("LLM not available — cannot optimize.")
        return
    # Simple re-parse of current titles as "plan" with better slotting
    titles = "\n".join(f"{a.start_time.strftime('%H:%M')}-{a.end_time.strftime('%H:%M')}: {a.title} [{a.category.value}]" for a in plan.activities)
    parsed = ai.parse_plan_text(titles, plan.plan_date, plan.wake_time, plan.sleep_time)
    if parsed.activities:
        plan.activities = parsed.activities
        save_current_plan()
        st.success("Schedule re-optimized for flow and buffers.")


# --------------------------------------------------------------------------- #
# Reschedule Wizard (the killer UX)
# --------------------------------------------------------------------------- #

def reschedule_wizard():
    if not st.session_state.show_reschedule:
        return

    act_id, remaining_pct = st.session_state.show_reschedule
    plan = st.session_state.plan
    act = plan.get_activity(act_id)
    if not act:
        st.session_state.show_reschedule = None
        return

    @st.dialog("Reschedule or Defer Task", width="large")
    def _dialog():
        st.markdown(f"**{act.title}**")
        st.caption(f"Original: {act.start_time.strftime('%H:%M')}–{act.end_time.strftime('%H:%M')} ({act.planned_duration_min} min) • {act.category.value}")

        remaining_min = int(act.planned_duration_min * (remaining_pct / 100.0)) if remaining_pct else act.planned_duration_min

        choice = st.radio(
            "What would you like to do?",
            [
                "Move remaining time to another day/time",
                "Split: keep some here, move the rest",
                "Mark as skipped / abandon for now",
                "Just update status (leave on today)",
            ],
            index=0,
        )

        if "Move remaining" in choice or "Split" in choice:
            target_date = st.date_input("Target date", value=plan.plan_date + timedelta(days=1))
            duration = st.slider("Duration to move (min)", 15, remaining_min + 30, remaining_min, step=5)

            # Suggest good slots
            suggestions = scheduler.suggest_reschedule_slots(
                target_date, duration, existing_plan=db.get_day_plan(target_date), preferred_start=act.start_time
            )

            slot_labels = [f"{s[0].strftime('%H:%M')}–{s[1].strftime('%H:%M')} — {s[2]}" for s in suggestions]
            if slot_labels:
                picked = st.selectbox("Suggested slots (conflict-checked)", slot_labels, index=0)
                picked_idx = slot_labels.index(picked)
                new_start = suggestions[picked_idx][0]
            else:
                new_start = st.time_input("Custom start time", value=time(9, 0))

            if st.button("✅ Confirm Move", type="primary"):
                new_act = scheduler.create_rescheduled_activity(act, target_date, new_start, duration)

                # Update original
                if "Split" in choice and remaining_pct > 0:
                    act.mark_partial(100 - remaining_pct, act.planned_duration_min - duration)
                else:
                    act.mark_skipped()

                # Add to target day
                target_plan = db.get_day_plan(target_date)
                target_plan.add_activity(new_act)
                db.save_day_plan(target_plan)

                save_current_plan()
                st.session_state.show_reschedule = None
                st.success(f"Moved to {target_date} at {new_start.strftime('%H:%M')}")
                st.rerun()

        elif "skipped" in choice:
            if st.button("Mark Skipped (do not reschedule)", type="primary"):
                act.mark_skipped()
                save_current_plan()
                st.session_state.show_reschedule = None
                st.rerun()

        else:
            # Just update status
            pct = st.slider("Completion %", 0, 100, remaining_pct or 30)
            if st.button("Update Status Only"):
                if pct == 0:
                    act.mark_skipped()
                elif pct == 100:
                    act.mark_done()
                else:
                    act.mark_partial(pct)
                save_current_plan()
                st.session_state.show_reschedule = None
                st.rerun()

        if st.button("Cancel"):
            st.session_state.show_reschedule = None
            st.rerun()

    _dialog()


# --------------------------------------------------------------------------- #
# Focus Timer (simple but delightful)
# --------------------------------------------------------------------------- #

def focus_timer_section():
    timer = st.session_state.focus_timer
    if not timer["active"]:
        return

    st.divider()
    st.markdown("### ⏱ Focus Session")

    remaining = max(0, int((timer["end_ts"] - datetime.now()).total_seconds()))
    mins, secs = divmod(remaining, 60)

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.markdown(f"**{timer['name']}** — {mins:02d}:{secs:02d} left")
    with col2:
        if st.button("✅ Finish Early"):
            _end_focus_timer(success=True)
            st.rerun()
    with col3:
        if st.button("❌ Cancel"):
            _end_focus_timer(success=False)
            st.rerun()

    # Auto refresh every ~8s while active
    if remaining > 0:
        st.empty()  # placeholder for future live progress
        # Streamlit doesn't have perfect live timers without JS, but rerun on interaction is fine


def _start_focus_timer(act: Activity):
    duration = min(50, max(20, act.planned_duration_min))  # default 25-50 min focus sprint
    end = datetime.now() + timedelta(minutes=duration)
    st.session_state.focus_timer = {
        "active": True,
        "activity_id": str(act.id),
        "end_ts": end,
        "name": act.title,
        "original_duration": duration,
    }
    # Mark in progress immediately
    act.status = Status.IN_PROGRESS
    save_current_plan()
    st.toast(f"Focus mode started — {duration} min sprint", icon="🎯")


def _end_focus_timer(success: bool):
    timer = st.session_state.focus_timer
    if not timer["active"]:
        return

    plan = st.session_state.plan
    act = plan.get_activity(UUID(timer["activity_id"]))
    if act:
        logged = timer["original_duration"]
        if success:
            if act.status == Status.IN_PROGRESS:
                act.mark_done()
            act.actual_duration_min = logged
        else:
            # partial credit
            pct = int((logged / max(1, act.planned_duration_min)) * 100)
            act.mark_partial(min(85, pct), logged)

    st.session_state.focus_timer = {"active": False, "activity_id": None, "end_ts": None, "name": ""}
    save_current_plan()


# --------------------------------------------------------------------------- #
# Stats Dashboard
# --------------------------------------------------------------------------- #

def stats_section():
    st.markdown("## 📊 Productivity Dashboard")

    # Period selector
    col1, col2 = st.columns(2)
    with col1:
        days_back = st.select_slider("Look back", options=[7, 14, 21, 30], value=14)
    end = date.today()
    start = end - timedelta(days=days_back)

    stats = db.get_productivity_stats(start, end)

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Avg Completion", f"{stats.avg_completion_rate*100:.0f}%", delta=f"{stats.streak_current}d streak")
    k2.metric("Deep Work (planned)", f"{stats.total_deep_work_planned_hrs:.1f}h")
    k3.metric("Deep Work Efficiency", f"{stats.deep_work_efficiency*100:.0f}%")
    k4.metric("Plan Accuracy (actual/planned)", f"{stats.avg_plan_accuracy:.2f}x")

    st.divider()

    # Category breakdown
    if stats.category_breakdown:
        st.markdown("#### Time by Category (last 14 days)")
        cat_df = pd.DataFrame([
            {"Category": k, "Planned (h)": v["planned_hrs"], "Completed (h)": v["completed_hrs"], "Rate": v["rate"]}
            for k, v in stats.category_breakdown.items()
        ])
        fig = px.bar(
            cat_df.melt(id_vars="Category", value_vars=["Planned (h)", "Completed (h)"]),
            x="Category", y="value", color="variable", barmode="group",
            color_discrete_map={"Planned (h)": "#6366f1", "Completed (h)": "#22c55e"},
        )
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

    # Insights
    st.markdown("#### AI Insights")
    recent_days = [db.get_day_plan(d) for d in db.list_dates_with_plans(8)]
    insight_text = ai.generate_daily_insights(stats, recent_days)
    st.markdown(insight_text)

    # History table
    with st.expander("Recent Days Detail"):
        hist = []
        for d in sorted(db.list_dates_with_plans(12), reverse=True):
            p = db.get_day_plan(d)
            if p.activities:
                hist.append({
                    "Date": d.isoformat(),
                    "Blocks": len(p.activities),
                    "Planned (h)": round(p.total_planned_min / 60, 1),
                    "Completion": f"{p.completion_rate*100:.0f}%",
                    "Deep Work (h)": round(p.deep_work_minutes / 60, 1),
                })
        if hist:
            st.dataframe(pd.DataFrame(hist), use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------- #
# Advanced Analysis Tab - High quality insights & visualizations
# --------------------------------------------------------------------------- #

def analysis_section():
    st.markdown("## 📈 Time & Productivity Analysis")

    today = date.today()

    # === Date Range Controls ===
    st.markdown("### Select Period")

    preset = st.radio(
        "Quick ranges",
        ["Last 7 days", "Last 14 days", "Last 30 days", "This week", "Last week", "Custom"],
        horizontal=True,
        key="analysis_preset"
    )

    if preset == "Last 7 days":
        start = today - timedelta(days=6)
        end = today
    elif preset == "Last 14 days":
        start = today - timedelta(days=13)
        end = today
    elif preset == "Last 30 days":
        start = today - timedelta(days=29)
        end = today
    elif preset == "This week":
        start = today - timedelta(days=today.weekday())
        end = today
    elif preset == "Last week":
        start = today - timedelta(days=today.weekday() + 7)
        end = start + timedelta(days=6)
    else:
        c1, c2 = st.columns(2)
        with c1:
            start = st.date_input("From", value=today - timedelta(days=13), key="analysis_start")
        with c2:
            end = st.date_input("To", value=today, key="analysis_end")

    if start > end:
        st.error("Start date must be before end date")
        return

    # Fetch data
    stats = db.get_productivity_stats(start, end)
    activities = db.get_activities_in_range(start, end)

    if not activities:
        st.info("No data in the selected range. Start planning more days!")
        return

    # Convert to DataFrame for analysis
    df = pd.DataFrame(activities)
    df["plan_date"] = pd.to_datetime(df["plan_date"])
    df["weekday"] = df["plan_date"].dt.day_name()

    # === Top KPIs ===
    st.markdown("### Period Overview")
    kpi_cols = st.columns(5)
    kpi_cols[0].metric("Days with Data", stats.days_count)
    kpi_cols[1].metric("Total Planned", f"{sum(df['planned_duration'])/60:.1f}h")
    kpi_cols[2].metric("Avg Daily Hours", f"{(sum(df['planned_duration'])/60) / max(1, stats.days_count):.1f}h")
    kpi_cols[3].metric("Overall Completion", f"{stats.avg_completion_rate*100:.0f}%")
    kpi_cols[4].metric("Deep Work Hours", f"{stats.total_deep_work_completed_hrs:.1f}h")

    st.divider()

    # === Category Analysis ===
    st.markdown("### Time Allocation & Productivity by Category")

    # Prepare category data
    cat_data = df.groupby("category").agg({
        "planned_duration": "sum",
        "actual_duration_min": "sum",
        "completion_pct": "mean"
    }).reset_index()
    cat_data.columns = ["Category", "Planned (min)", "Actual (min)", "Avg Completion %"]
    cat_data["Planned (h)"] = cat_data["Planned (min)"] / 60
    cat_data["Completed (h)"] = cat_data["Actual (min)"] / 60
    cat_data["Completion Rate"] = cat_data["Avg Completion %"] / 100

    # Chart 1: Pie - Time Distribution
    col1, col2 = st.columns(2)
    with col1:
        fig_pie = px.pie(
            cat_data, 
            values="Planned (h)", 
            names="Category",
            title="Where Your Time Went (Planned Hours)",
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        fig_pie.update_layout(height=380)
        st.plotly_chart(fig_pie, use_container_width=True)

    # Chart 2: Grouped Bar - Planned vs Completed
    with col2:
        fig_bar = px.bar(
            cat_data.melt(id_vars="Category", value_vars=["Planned (h)", "Completed (h)"]),
            x="Category", y="value", color="variable",
            barmode="group",
            title="Planned vs Actually Spent by Category",
            color_discrete_map={"Planned (h)": "#6366f1", "Completed (h)": "#22c55e"}
        )
        fig_bar.update_layout(height=380, yaxis_title="Hours")
        st.plotly_chart(fig_bar, use_container_width=True)

    # Chart 3: Completion Rate by Category
    fig_comp = px.bar(
        cat_data.sort_values("Completion Rate", ascending=True),
        x="Completion Rate", y="Category",
        orientation="h",
        title="Productivity (Completion Rate) by Category",
        color="Completion Rate",
        color_continuous_scale="RdYlGn",
        range_color=[0, 1]
    )
    fig_comp.update_layout(height=320, xaxis_tickformat=".0%")
    st.plotly_chart(fig_comp, use_container_width=True)

    st.divider()

    # === Trends Over Time ===
    st.markdown("### Trends Over the Period")

    daily = df.groupby("plan_date").agg({
        "planned_duration": "sum",
        "actual_duration_min": "sum"
    }).reset_index()
    daily["completion"] = daily.apply(
        lambda x: min(1.0, x["actual_duration_min"] / x["planned_duration"]) if x["planned_duration"] > 0 else 0, axis=1
    )
    daily["date_str"] = daily["plan_date"].dt.strftime("%b %d")

    # Daily completion trend
    fig_trend = px.line(
        daily, x="date_str", y="completion",
        title="Daily Completion Rate Trend",
        markers=True
    )
    fig_trend.update_layout(height=300, yaxis_tickformat=".0%", yaxis_title="Completion %")
    st.plotly_chart(fig_trend, use_container_width=True)

    # Category hours per day (stacked)
    cat_daily = df.groupby(["plan_date", "category"])["planned_duration"].sum().reset_index()
    cat_daily["date_str"] = cat_daily["plan_date"].dt.strftime("%b %d")
    fig_stack = px.bar(
        cat_daily, x="date_str", y="planned_duration", color="category",
        title="Daily Time by Category (Planned Minutes)",
        barmode="stack"
    )
    fig_stack.update_layout(height=320)
    st.plotly_chart(fig_stack, use_container_width=True)

    st.divider()

    # === Weekday Analysis ===
    st.markdown("### Productivity by Day of Week")

    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    wd = df.groupby("weekday").agg({
        "planned_duration": "mean",
        "actual_duration_min": "mean"
    }).reindex(weekday_order).reset_index()
    wd["completion"] = wd.apply(lambda x: min(1, x["actual_duration_min"] / x["planned_duration"]) if x["planned_duration"] > 0 else 0, axis=1)

    fig_wd = px.bar(
        wd, x="weekday", y="completion",
        title="Average Completion Rate by Day of Week",
        color="completion",
        color_continuous_scale="RdYlGn"
    )
    fig_wd.update_layout(height=300, yaxis_tickformat=".0%")
    st.plotly_chart(fig_wd, use_container_width=True)

    st.divider()

    # === High-Quality Insights ===
    st.markdown("### 🔍 Key Insights & Recommendations")

    insights = []

    # Computed insights
    if stats.category_breakdown:
        best_cat = max(stats.category_breakdown.items(), key=lambda x: x[1]["rate"])
        worst_cat = min(stats.category_breakdown.items(), key=lambda x: x[1]["rate"])

        insights.append(f"**Best performing category**: {best_cat[0]} ({best_cat[1]['rate']*100:.0f}% completion)")
        insights.append(f"**Needs attention**: {worst_cat[0]} ({worst_cat[1]['rate']*100:.0f}% completion)")

        edu_time = stats.category_breakdown.get("Education", {}).get("planned_hrs", 0)
        work_time = stats.category_breakdown.get("Work", {}).get("planned_hrs", 0)
        if edu_time > work_time * 1.5:
            insights.append("You are spending significantly more time on Education than Work — great for your MLE transition.")

    # Weekday insight
    best_wd = wd.loc[wd["completion"].idxmax(), "weekday"] if not wd.empty else None
    if best_wd:
        insights.append(f"Your highest average completion is on **{best_wd}**.")

    # LLM-powered summary for the period
    try:
        period_stats = stats
        sample_days = sorted(set([r["plan_date"] for r in activities]))[:5]
        recent_sample = [db.get_day_plan(d) for d in sample_days]
        llm_text = ai.generate_daily_insights(period_stats, recent_sample)
        insights.append("**AI Summary for this period:**")
        insights.append(llm_text)
    except Exception:
        pass

    for ins in insights:
        st.markdown(f"• {ins}")

    # Raw data table
    with st.expander("Detailed Category Data"):
        st.dataframe(cat_data[["Category", "Planned (h)", "Completed (h)", "Completion Rate"]].style.format({
            "Planned (h)": "{:.1f}",
            "Completed (h)": "{:.1f}",
            "Completion Rate": "{:.0%}"
        }), use_container_width=True)


# --------------------------------------------------------------------------- #
# EOD Review (reflection)
# --------------------------------------------------------------------------- #

def eod_review_section():
    plan = st.session_state.plan
    if plan.plan_date > date.today():
        return  # only for today or past

    st.divider()
    st.markdown("### 🌙 End-of-Day Reflection")

    if plan.reflection_completed:
        st.success("Reflection saved for this day. Great discipline.")
        return

    with st.form("eod_form"):
        what_went_well = st.text_area("What went well today?", height=70)
        blockers = st.text_area("What blocked you or surprised you?", height=70)
        tomorrow_seed = st.text_area("One thing you want to protect or change tomorrow?", height=70)

        submitted = st.form_submit_button("Save Reflection + Generate Tomorrow Seed", type="primary")
        if submitted:
            plan.notes = f"### Reflection\n**Went well:** {what_went_well}\n\n**Blockers:** {blockers}\n\n**Tomorrow focus:** {tomorrow_seed}"
            plan.reflection_completed = True
            save_current_plan()
            st.success("Reflection saved. Use it tomorrow when planning.")
            st.rerun()


# --------------------------------------------------------------------------- #
# Main App Flow
# --------------------------------------------------------------------------- #

def main():
    init_session()
    sidebar()
    header()

    # Tabs for main areas
    tab_plan, tab_analysis, tab_stats, tab_history = st.tabs(["📅 Plan & Execute", "📈 Analysis", "📊 Stats & Insights", "📜 History"])

    with tab_plan:
        # === Prominent future planning section (the main request) ===
        plan_ahead_section()
        st.divider()

        # Small attractive KPI row for current day (visual polish)
        plan = st.session_state.plan
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        with kpi1:
            st.markdown(f'<div class="kpi-chip"><div class="metric-value">{plan.total_planned_min // 60}h {plan.total_planned_min % 60}m</div><div class="metric-label">Planned Today</div></div>', unsafe_allow_html=True)
        with kpi2:
            deep = plan.deep_work_minutes // 60
            st.markdown(f'<div class="kpi-chip"><div class="metric-value">{deep}h</div><div class="metric-label">Deep Work</div></div>', unsafe_allow_html=True)
        with kpi3:
            st.markdown(f'<div class="kpi-chip"><div class="metric-value">{len(plan.activities)}</div><div class="metric-label">Blocks</div></div>', unsafe_allow_html=True)
        with kpi4:
            comp = int(plan.completion_rate * 100)
            st.markdown(f'<div class="kpi-chip"><div class="metric-value">{comp}%</div><div class="metric-label">Completion</div></div>', unsafe_allow_html=True)

        st.markdown("")

        # Safety banner if something is wrong
        plan = st.session_state.plan
        if plan.plan_date != st.session_state.current_date:
            st.error(f"**Internal state error**: Loaded plan is for {plan.plan_date} but current_date is {st.session_state.current_date}. This should not happen. Reloading correct plan...")
            st.session_state.plan = db.get_day_plan(st.session_state.current_date)
            st.rerun()

        # Current day input + timeline
        input_section()
        st.divider()
        timeline_section()
        reschedule_wizard()
        focus_timer_section()
        eod_review_section()

    with tab_analysis:
        analysis_section()

    with tab_stats:
        stats_section()

    with tab_history:
        st.markdown("### Past Days")
        dates = db.list_dates_with_plans(30)
        if dates:
            chosen = st.selectbox("Load a past day", dates, format_func=lambda d: f"{d} ({(date.today()-d).days}d ago)")
            if st.button("Load Selected Day"):
                load_plan_for_date(chosen)
                st.rerun()
        else:
            st.info("No historical data yet. Complete a few days to see trends.")

    # Footer
    st.caption("Built with ❤️ for builders who want to own their time. • Data lives locally in `data/planner.db`")


if __name__ == "__main__":
    main()
