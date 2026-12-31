"""
Streamlit frontend for FinSight.

Connects to the FastAPI backend configured via FINSIGHT_API_URL
(default: http://localhost:8000). Supports optional Bring-Your-Own-Key (BYOK)
settings in the sidebar without persisting or logging API keys.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import os
import time

import requests
import streamlit as st


API_BASE_URL = os.getenv("FINSIGHT_API_URL", "http://localhost:8000").rstrip("/")

PROVIDER_PRESETS: dict[str, tuple[str | None, str | None]] = {
    "Server Default (.env)": (None, None),
    "Google AI Studio (Gemini Free)": (
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "gemini-2.5-flash",
    ),
    "Groq (Free Open Models)": (
        "https://api.groq.com/openai/v1",
        "llama-3.3-70b-versatile",
    ),
    "GitHub Models": (
        "https://models.inference.ai.azure.com",
        "gpt-4o-mini",
    ),
    "OpenAI": (None, "gpt-4o-mini"),
    "Custom OpenAI-Compatible": ("", ""),
}

st.set_page_config(
    page_title="FinSight — SEC 10-K Intelligence",
    layout="wide",
)

st.title("FinSight")
st.caption(
    "Hybrid Retrieval (BM25 + BGE-large + RRF) & Multi-Agent Financial "
    "Intelligence over SEC 10-K filings."
)

# ---------------------------------------------------------------------------
# Sidebar configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Query Settings")
    selected_companies = st.multiselect(
        "Company filter (optional)",
        options=["AAPL", "MSFT", "NVDA", "GOOGL", "META"],
        default=[],
        help="Leave empty to let the Router detect companies from your question.",
    )
    top_k = st.slider("Retrieved chunks per company", min_value=3, max_value=15, value=8)
    run_evaluation = st.checkbox("Run post-hoc evaluation", value=True)

    st.divider()
    st.header("LLM Provider (BYOK Optional)")
    provider_label = st.selectbox(
        "Provider preset",
        options=list(PROVIDER_PRESETS.keys()),
    )
    preset_base_url, preset_model = PROVIDER_PRESETS[provider_label]

    llm_api_key = st.text_input(
        "API Key (kept in memory only)",
        type="password",
        placeholder="Optional if configured on server",
    )
    llm_base_url = st.text_input(
        "Base URL",
        value=preset_base_url or "",
        placeholder="Optional OpenAI-compatible URL",
    )
    llm_model = st.text_input(
        "Model",
        value=preset_model or "",
        placeholder="Optional model name override",
    )

# ---------------------------------------------------------------------------
# Main query form
# ---------------------------------------------------------------------------
example_queries = [
    "What was Apple's net sales in 2025?",
    "What risks does Meta identify for its business?",
    "Compare Microsoft and Google's cloud businesses.",
    "Compare Apple's and NVIDIA's supply-chain risks",
]

with st.expander("Example questions"):
    for example in example_queries:
        st.code(example, language=None)

query = st.text_area(
    "Ask a financial or business question about AAPL, MSFT, NVDA, GOOGL, or META",
    height=100,
    placeholder="e.g., Compare Microsoft's and Google's cloud revenue drivers.",
)

if st.button("Analyze 10-K Filings", type="primary"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        payload: dict[str, object] = {
            "query": query.strip(),
            "company_filters": selected_companies or None,
            "top_k": top_k,
            "run_evaluation": run_evaluation,
        }
        if llm_api_key.strip():
            payload["llm_api_key"] = llm_api_key.strip()
        if llm_base_url.strip():
            payload["llm_base_url"] = llm_base_url.strip()
        if llm_model.strip():
            payload["llm_model"] = llm_model.strip()

        with st.spinner("Routing query and analyzing SEC 10-K filings..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/query",
                    json=payload,
                    timeout=120,
                )
            except requests.RequestException as exc:
                st.error(f"Could not reach FinSight API at {API_BASE_URL}: {exc}")
                st.stop()

        if response.status_code != 200:
            st.error(f"API error ({response.status_code}): {response.text}")
            st.stop()

        data = response.json()
        routing = data["routing_decision"]

        st.subheader("Routing Decision")
        col1, col2, col3 = st.columns(3)
        col1.metric("Query Type", routing["query_type"])
        col2.metric("Companies", ", ".join(routing["companies"]) or "None")
        col3.metric("Agents", ", ".join(routing["agents"]) or "None")

        if data["status"] == "needs_clarification":
            st.warning(data.get("clarification_reason") or "Clarification required.")
            st.stop()

        st.subheader("Answer")
        st.write(data.get("final_answer") or "")

        if data.get("insufficient_evidence"):
            st.info("Note: The retrieved filings did not contain complete evidence for this query.")

        conf = data.get("confidence_score")
        breakdown = data.get("confidence_breakdown")
        timing = data.get("timing", {})
        usage = data.get("total_usage", {})

        st.subheader("Confidence & Telemetry")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Confidence (heuristic)", f"{conf:.2f}" if conf is not None else "N/A")
        m2.metric("Total Latency", f"{timing.get('total_ms', 0.0):.1f} ms")
        m3.metric("Retrieval Latency", f"{timing.get('retrieval_ms', 0.0):.1f} ms")
        m4.metric("Total Tokens", str(usage.get("total_tokens", 0)))

        if breakdown:
            st.caption(
                f"citation_accuracy={breakdown['citation_accuracy']:.2f} | "
                f"retrieval_relevance={breakdown['retrieval_relevance']:.2f} | "
                f"hallucination_rate={breakdown['hallucination_rate']:.2f} — "
                f"{breakdown['basis_note']}"
            )

        conflicts = data.get("conflicts_or_inconsistencies") or []
        if conflicts:
            st.subheader("Conflicts & Inconsistencies")
            for conflict in conflicts:
                st.markdown(
                    f"- **{conflict['topic']}** (`{conflict['resolution_status']}`): "
                    f"{conflict['description']}"
                )

        limitations = data.get("limitations") or []
        if limitations:
            st.subheader("Limitations")
            for item in limitations:
                st.markdown(f"- {item}")

        citations = data.get("citations") or []
        st.subheader(f"Verified Citations ({len(citations)})")
        for cit in citations:
            label = (
                f"{cit['chunk_id']} — {cit['company_ticker']} "
                f"{cit['filing_year']} {cit['filing_type']} ({cit['section_name']})"
            )
            with st.expander(label):
                st.write(
                    f"Offsets: `{cit['char_start']}`–`{cit['char_end']}` | "
                    f"Section ID: `{cit['section_id']}`"
                )
                if cit.get("quote"):
                    st.markdown(f"> {cit['quote']}")

        if data.get("evaluation_status") == "pending":
            req_id = data["request_id"]
            with st.expander("Post-hoc Evaluation Report"):
                report_data = None
                for _ in range(10):
                    eval_resp = requests.get(
                        f"{API_BASE_URL}/evaluations/{req_id}",
                        timeout=10,
                    )
                    if eval_resp.status_code == 200:
                        eval_payload = eval_resp.json()
                        if eval_payload["status"] in ("completed", "failed", "not_found"):
                            report_data = eval_payload
                            break
                    time.sleep(0.25)

                if report_data and report_data["status"] == "completed":
                    rep = report_data["report"]
                    hb = rep["hallucination_breakdown"]
                    st.write(
                        f"Method: `{rep['evaluation_method']}` | "
                        f"Citation Accuracy: `{rep['citation_accuracy']:.3f}` | "
                        f"Hallucination Rate: `{rep['overall_hallucination_rate']:.3f}`"
                    )
                    st.json(hb)
                elif report_data and report_data["status"] == "failed":
                    st.error(f"Evaluation failed: {report_data.get('error')}")
                else:
                    st.info(f"Evaluation still running (request_id={req_id}).")
