# Newsletter Agent (LangGraph)

An autonomous agent that turns one plain-English goal into a finished weekly newsletter:

> "Create a weekly newsletter on latest AI agent news and send it to our subscribers."

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # add your API key
streamlit run app.py        # web UI
python agent.py --mode human   # or CLI (autonomous | human)
```

```python
from agent import run_newsletter_agent
run_newsletter_agent("Create a weekly newsletter on latest AI agent news and send it to our subscribers.")
```

## Architecture

```
START → plan → research → select → summarize → write → critique ─┐
                                        ▲                          │ score < 8 and revisions left
                                        └──────────────────────────┘
critique (approved or budget spent) ─► autonomous: publish → END
                                     ─► human:      human_review ─ approve → publish
                                                         │         revise  → write (loop)
                                                         └ reject → END
```

| Requirement | Where |
|---|---|
| Multi-step reasoning | 8-node LangGraph in `agent.py` |
| Tool use | `web_search`, `fetch_article`, `render_newsletter_html`, `send_email_simulated` (`tools.py`) + LLM summarizer |
| Self-reflection | `critique_node` scores the draft (fidelity, structure, subject line…); below 8/10 it loops back to `write` with the issues (max `MAX_REVISIONS`) |
| One-call autonomy | `run_newsletter_agent(goal)` |
| Autonomous vs Human-in-the-Loop | `mode` arg / sidebar toggle; HITL uses LangGraph `interrupt()` + checkpointer, so the run pauses and resumes |
| Frontend | Streamlit (`app.py`) with live trace, preview, approve/revise/reject |

## Design notes

- **Hallucination guards:** summaries are generated only from fetched article text (falls back to the search snippet), and the writer's links are filtered to URLs that were actually researched.
- **Search resilience:** Tavily (if key set) → DuckDuckGo news → Google News RSS.
- **Provider-agnostic:** swap Claude/OpenAI/Gemini/Ollama via `.env` (`init_chat_model`).
- **Output:** "sent" emails are saved to `outputs/` as `.html` and `.md`, and printed with subject/recipients.
