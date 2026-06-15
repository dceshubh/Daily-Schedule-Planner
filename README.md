# Daily Schedule Planner

**Voice or text → a schedule that actually follows what you said.**

An intelligent daily planner that respects your exact times and wording while adding just the right amount of structure. Speak or type your day naturally, get precise blocks with intelligent categorization, handle conflicts gracefully, and deeply understand where your time is going with a rich Analysis dashboard.

Built by a Sr. SDE transitioning to MLE — designed for people who take their time (and their learning) seriously.

## Core Philosophy

- **Voice or Text → Structured Day** in seconds.
- **Zero tolerance for silent conflicts** — the app detects overlaps and helps you resolve them intelligently.
- **Status is truth**: Done / Partial / Not Done with frictionless reschedule paths for unfinished work.
- **Category intelligence**: Auto-classifies into Work (DFM etc), Education (AI/ML/Systems/Interview), Travel, Personal — with LLM fallback deduction.
- **Stats that matter**: Not vanity metrics. Real completion accuracy, deep-work ratio, plan-vs-reality deltas, category trends.
- **Designed for MLE interview readiness** — this project itself demonstrates agents, structured LLM output, stateful UI, time-series analytics, and production Python patterns.

## Key Features

### 1. Multimodal Input
- **Text box**: "Tomorrow: 9-11 deep work on DFM v2, 2hr Interview Kickstart LeetCode medium, lunch 12:30, 3pm capstone project sync, gym 6pm, read 1 chapter of Hands-on ML"
- **Voice**: Click mic → speak naturally → transcribed via Whisper → parsed same as text. Works great even with accents and filler words.

### 2. Intelligent Schedule Generation
- LLM (gpt-4o-mini) extracts timed blocks, estimates missing durations intelligently.
- Auto time-slotting respecting your wake/lunch/sleep preferences.
- **Conflict engine**: Detects overlaps, back-to-back with no buffer, unrealistic densities.
- Proposes 2-3 resolution options powered by LLM (shift, shorten, drop, reorder).

### 3. Live Interactive Calendar
- Beautiful vertical timeline with color-coded category badges.
- One-click status changes:
  - ✅ Mark Done
  - 🟡 Partial (with % slider + actual minutes logged)
  - ❌ Not Done → immediately opens **Reschedule Wizard**
- Inline edit title, times, notes, category.
- "Start Focus" button launches in-app Pomodoro-style timer (25/50min) that auto-updates status to In Progress + logs actual time on finish.
- Drag-free but fast reordering via "Move up/down" or "Change time" form.

### 4. Reschedule Intelligence (The Killer Feature)
When you mark something Not Done or Partial:
- **Quick actions**: Tomorrow same slot, +1 day, this weekend, "backlog".
- **Smart split**: "Keep 30min here (mark partial), move remaining 50min to..."
- Full date + time picker + conflict check before commit.
- Option to "defer decision" (stays in current day as Not Done for later review).

### 5. Smart Categorization (Multi-layer)
Priority order:
1. **Explicit signals**: "DFM", "Delivery Foundation", "interview kickstart", "capstone", "leetcode", "system design" etc → strong category.
2. **LLM deduction**: "Review the attention paper" → Education. "Drive to airport for client" → Travel. "Cook dinner with family" → Personal.
3. **Heuristics + history**: If you usually put "gym" under Personal but sometimes Health, remembers preference.

Categories today:
- **Work** (deep blue): DFM, Amazon delivery, production work
- **Education** (emerald): AI, Agents, ML, Neural Nets, Systems Design, DSA, Coding, Interviews, Capstone
- **Travel / Outing** (amber): Commute, flights, errands that take you out, social outings
- **Personal** (violet): Meals, rest, family, hobbies, chores, exercise (unless specified as outing)
- **Health/Fitness** (rose) — bonus emerging category

### 6. Productivity Stats & Insights (Dashboard)
- **Daily KPIs**: Completion %, Deep Work Hours Delivered, Plan Accuracy (planned vs actual duration), Focus Score.
- **Category Breakdown**: Time allocation + completion rate per bucket (reveals if you over-plan Education but under-deliver).
- **Trends** (last 7/14/30 days): Line charts for completion rate, deep work consistency, "reality ratio" (actual/planned duration).
- **AI Weekly Insights**: "You are 23% more likely to finish Education blocks when scheduled before 11am. Your Personal tasks overrun by avg 18min."
- Streaks, best/worst days of week, top time-wasters (by category or recurring title).

### 7. Extra Power Features
- **End-of-Day Review**: Structured reflection form (3 questions) → saves + LLM generates "Tomorrow's seed plan" (carries over unfinished + suggests realistic load).
- **Backlog**: Dedicated home for deferred items. One-click "Schedule into [date]".
- **History Browser**: Click any past date → see exact plan, what you actually did, notes, reflection.
- **"Optimize My Day"**: LLM re-proposes the entire schedule for better energy matching / deep-work clustering / buffer.
- **Templates**: "Standard Deep Learning Day", "Interview Sprint Day", "Light Recovery Day" — load and tweak.
- **Export**: Download day as .ics (import to Google/Apple Calendar) or JSON.

## Tech Stack & Architecture Highlights (MLE-relevant)

- **Python 3.11+**, **Streamlit** (reactive UI + custom HTML/JS components for timeline)
- **Pydantic v2** for all models (structured output contract)
- **OpenAI SDK**: GPT-4o-mini (or your choice) + Whisper-1 for STT. Fully swappable to Groq / Anthropic / Ollama via small adapter.
- **SQLite** (zero-config, rich time-series queries for stats)
- **Plotly** for beautiful interactive analytics (no matplotlib ugliness)
- Clean layered architecture: `core/models → db → scheduler → ai → ui/components`

This project demonstrates:
- LLM as structured reasoning engine (not just chat)
- Human-in-the-loop conflict resolution
- Real-time stateful UI with complex workflows
- Production data modeling + analytics
- Voice → intent → action loop

## Getting Started

### 1. Setup

```bash
cd "Daily Schedule Planner"
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env
# edit .env and put your OPENAI_API_KEY
```

### 2. Run

```bash
# Activate venv you created above
source .venv/bin/activate
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

**First run behavior**:
- Creates `data/planner.db`
- Seeds 4 realistic sample days (including tomorrow with 2 starter blocks) so the UI feels alive immediately.
- Sidebar will show "Heuristic mode" until you add your OpenAI key.

### 3. First Use

1. Go to Tomorrow (default).
2. Either type or use the mic to describe your day.
3. Hit **Generate Schedule**.
4. If conflicts appear, pick a resolution or edit manually.
5. Play with marking tasks done/partial — watch the reschedule flow and stats update live.

## Getting Full Intelligence (Recommended)

The app works in **heuristic mode** without any API key (you can still generate schedules, mark status, reschedule, see stats).

For the magic:
1. Get an OpenAI key at https://platform.openai.com/api-keys (very cheap for this use — a few cents per week).
2. Put it in `.env` as `OPENAI_API_KEY=sk-...`
3. Restart the app.

You now get:
- High-quality natural language → perfect timed blocks
- Accurate smart categorization (DFM → Work, "Claude tool calling practice" → Education, etc.)
- Voice transcription via Whisper (excellent even with technical jargon)
- LLM-powered conflict resolution proposals
- Weekly AI insights that are actually useful

## Configuration Tips

- Tweak `DEFAULT_WAKE_TIME` etc in `.env` to match your rhythm — the scheduler respects them.
- You can change `LLM_MODEL` to `gpt-4o` for higher quality (slower + more expensive) or use local models via Ollama + LiteLLM if you want zero cost.

## Roadmap / Ideas for Extension (Great for Portfolio)

- [ ] Multi-day "Week View" with drag across days (requires custom component)
- [ ] Integration with actual Google Calendar (bidirectional sync)
- [ ] Energy-level aware scheduling (user rates 1-5 energy per block historically)
- [ ] "Agent mode": background job that proposes plan every evening based on your goals + calendar + recent reflections
- [ ] RAG over your past reflections/notes for "What usually blocks me on Education days?"
- [ ] Mobile PWA friendly layout + offline support via streamlit + local SQLite

## License

MIT — use it, fork it, make it yours. If you build something cool on top (especially MLE-focused), I'd love to hear.

---

Built with ❤️ by Shubham Varshney as part of his Sr. SDE → MLE transition journey.
