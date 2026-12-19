"""Streamlit front end:  streamlit run app.py"""
import streamlit as st
import streamlit.components.v1 as components

from agent import DEFAULT_GOAL, MODES, NewsletterAgent
import tools as T

st.set_page_config(page_title="Newsletter Agent", page_icon="📰", layout="wide")

if "agent" not in st.session_state:
    st.session_state.agent = NewsletterAgent()
    st.session_state.run = None

agent: NewsletterAgent = st.session_state.agent

st.title("📰 Newsletter Agent")
st.caption("Plan → Research → Select → Summarize → Write → Self-critique → (Human review) → Send")

with st.sidebar:
    st.header("Settings")
    mode_label = st.radio("Mode", list(MODES.values()), help="Human-in-the-Loop pauses for your approval before sending.")
    mode = next(k for k, v in MODES.items() if v == mode_label)
    goal = st.text_area("Goal", DEFAULT_GOAL, height=120)
    run_clicked = st.button("🚀 Run agent", type="primary", use_container_width=True)


def drive(fn, *args):
    """Run an agent step while streaming progress into a status box."""
    with st.status("Agent working…", expanded=True) as box:
        result = fn(*args, lambda node, msg: st.write(f"**{node}** · {msg}"))
        label = {"error": "Failed", "awaiting_review": "Waiting for your review"}.get(result["status"], "Done")
        box.update(label=label, state="error" if result["status"] == "error" else "complete")
    st.session_state.run = result
    st.rerun()


if run_clicked:
    drive(lambda on_event: agent.start(goal, mode, on_event))

run = st.session_state.run
if run:
    state, status = run["state"], run["status"]

    if status == "error":
        st.error(f"Agent failed: {run['error']}")

    elif status == "awaiting_review":
        review = run["review"]
        st.subheader("Review the draft")
        crit = review.get("critique") or {}
        st.info(f"Agent self-critique score: **{crit.get('score')}/10**  ·  Issues: {crit.get('issues') or 'none'}")
        components.html(T.render_newsletter_html.invoke({"newsletter": review["draft"]}), height=700, scrolling=True)
        feedback = st.text_area("Feedback for revision (optional)")
        c1, c2, c3 = st.columns(3)
        thread = run["thread_id"]
        if c1.button("✅ Approve & send", use_container_width=True):
            drive(lambda cb: agent.resume(thread, {"action": "approve"}, cb))
        if c2.button("✏️ Request changes", use_container_width=True):
            drive(lambda cb: agent.resume(thread, {"action": "revise", "feedback": feedback}, cb))
        if c3.button("🛑 Reject", use_container_width=True):
            drive(lambda cb: agent.resume(thread, {"action": "reject"}, cb))

    elif status == "sent":
        out = state["output"]
        st.success(f"Simulated send complete to {out['to']}")
        st.markdown(f"**Subject:** {out['subject']}")
        tab1, tab2 = st.tabs(["HTML preview", "Markdown"])
        with tab1:
            components.html(out["html"], height=800, scrolling=True)
        with tab2:
            st.code(out["markdown"], language="markdown")
        d1, d2 = st.columns(2)
        d1.download_button("Download HTML", out["html"], "newsletter.html", "text/html")
        d2.download_button("Download Markdown", out["markdown"], "newsletter.md", "text/markdown")

    elif status == "rejected":
        st.warning("Draft rejected - nothing was sent.")

    with st.expander("Agent trace (reasoning steps)"):
        for line in state.get("log", []):
            st.write("• " + line)
else:
    st.info("Choose a mode, then click **Run agent** in the sidebar.")
