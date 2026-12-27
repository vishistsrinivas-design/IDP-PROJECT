import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Smart Scan Strategy Simulator", page_icon="📡", layout="wide")
st.title("Smart Scan Strategy for Electronic Warfare")
st.caption("Offline scheduling simulator • synthetic data only • no radio transmission")

st.info("Prototype status: approximately 50% complete. The basic simulation and scheduler comparison are working. Some testing, result handling and interface improvements are still pending.")

with st.expander("Current development status", expanded=False):
    st.markdown("**Working in this version**")
    st.markdown("- Create a small simulated scan scenario and generate sample activity.\n- Run the round-robin and adaptive scheduling methods.\n- Compare basic coverage, activity-hit rate and revisit intervals.")
    st.markdown("**Still being developed**")
    st.markdown("- Testing with more scenarios and checking unusual inputs.\n- Fine-tuning the score weights based on test results.\n- Improving result export and the dashboard layout.")

with st.sidebar:
    st.header("Scenario setup")
    n_tasks = st.slider("Number of simulated scan tasks", 3, 12, 6)
    scan_budget = st.slider("Scan budget (time slots)", 10, 200, 60, step=5)
    seed = st.number_input("Random seed", min_value=0, max_value=99999, value=42)
    activity_level = st.select_slider("Overall activity", options=["Low", "Medium", "High"], value="Medium")
    st.markdown("---")
    st.subheader("Adaptive score weights")
    w_priority = st.slider("Task priority weight", 0.0, 1.0, 0.40, 0.05)
    w_activity = st.slider("Recent activity weight", 0.0, 1.0, 0.35, 0.05)
    w_age = st.slider("Time-since-last-scan weight", 0.0, 1.0, 0.25, 0.05)

rng = np.random.default_rng(int(seed))
activity_scale = {"Low": 0.25, "Medium": 0.50, "High": 0.78}[activity_level]
tasks = pd.DataFrame({
    "Task": [f"Region / Channel {i+1}" for i in range(n_tasks)],
    "Priority": rng.integers(1, 6, n_tasks),
    "Activity probability": np.clip(rng.uniform(0.15, 0.85, n_tasks)*activity_scale*1.5, 0.05, 0.95)
})
tasks["Activity probability"] = tasks["Activity probability"].round(2)

events = rng.random((n_tasks, int(scan_budget))) < tasks["Activity probability"].to_numpy()[:, None]

def run_round_robin():
    return [i % n_tasks for i in range(int(scan_budget))]

def run_adaptive():
    last = np.full(n_tasks, -10_000, dtype=int)
    recent = np.zeros(n_tasks, dtype=float)
    schedule = []
    for t in range(int(scan_budget)):
        recent = 0.75 * recent + 0.25 * events[:, t].astype(float)
        age = t - last
        p = tasks["Priority"].to_numpy(dtype=float) / 5.0
        a = recent
        age_norm = np.minimum(age / max(1, n_tasks*2), 1.0)
        score = w_priority*p + w_activity*a + w_age*age_norm
        chosen = int(np.argmax(score))
        schedule.append(chosen)
        last[chosen] = t
    return schedule

def metrics(schedule):
    visits = [[] for _ in range(n_tasks)]
    for t, task in enumerate(schedule):
        visits[task].append(t)
    gaps = []
    for visit_times in visits:
        if len(visit_times) > 1:
            gaps.extend(np.diff(visit_times).tolist())
        else:
            gaps.append(float(scan_budget))
    total = len(schedule)
    return {
        "Task coverage": float(np.mean([len(v) > 0 for v in visits]) * 100),
        "Activity-hit rate": float(np.sum([events[task, t] for t, task in enumerate(schedule)]) / max(1, total) * 100),
        "Average revisit interval": float(np.mean(gaps)) if gaps else 0.0,
        "Maximum revisit interval": float(np.max(gaps)) if gaps else 0.0,
        "Scan slots used": total,
        "Budget utilization": float(total / max(1, scan_budget) * 100)
    }

rr = run_round_robin()
adaptive = run_adaptive()
m_rr, m_ad = metrics(rr), metrics(adaptive)

c1, c2 = st.columns([1, 1])
with c1:
    st.subheader("Synthetic scan tasks")
    st.dataframe(tasks, use_container_width=True, hide_index=True)
with c2:
    st.subheader("Scenario settings")
    st.metric("Scan slots", scan_budget)
    st.metric("Simulated tasks", n_tasks)
    st.metric("Generated activity events", int(events.sum()))

st.markdown("---")
st.subheader("Scheduler comparison")
comparison = pd.DataFrame({
    "Metric": list(m_rr.keys()),
    "Round-robin": list(m_rr.values()),
    "Adaptive smart scan": list(m_ad.values())
})
st.dataframe(comparison, use_container_width=True, hide_index=True)

col1, col2, col3 = st.columns(3)
col1.metric("Adaptive task coverage", f"{m_ad['Task coverage']:.1f}%")
col2.metric("Adaptive activity-hit rate", f"{m_ad['Activity-hit rate']:.1f}%")
col3.metric("Adaptive average revisit", f"{m_ad['Average revisit interval']:.1f} slots")

fig, ax = plt.subplots(figsize=(10, 3.5))
x = np.arange(n_tasks)
rr_counts = np.bincount(rr, minlength=n_tasks)
ad_counts = np.bincount(adaptive, minlength=n_tasks)
width = 0.36
ax.bar(x - width/2, rr_counts, width, label="Round-robin")
ax.bar(x + width/2, ad_counts, width, label="Adaptive")
ax.set_xticks(x, tasks["Task"], rotation=25, ha="right")
ax.set_ylabel("Number of scans")
ax.set_title("Scan allocation by task")
ax.legend()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Initial scan sequence preview")
sequence = pd.DataFrame({
    "Time slot": np.arange(1, int(scan_budget) + 1),
    "Round-robin task": [tasks.iloc[i]["Task"] for i in rr],
    "Adaptive task": [tasks.iloc[i]["Task"] for i in adaptive],
    "Synthetic event at selected task (adaptive)": [bool(events[i, t]) for t, i in enumerate(adaptive)]
})
st.dataframe(sequence.head(30), use_container_width=True, hide_index=True)
st.caption("The table shows the first 30 slots. Metrics are generated from the current synthetic scenario and will change when scenario settings or the random seed change.")

st.caption("Development note: saving results as a report and running several scenarios automatically are not included in this version yet.")

with st.expander("How the prototype works"):
    st.markdown("""
    1. Scenario setup creates a configurable set of simulated regions/channels with priority values.
    2. A seeded random generator creates synthetic activity events.
    3. The baseline scheduler visits tasks in fixed round-robin order.
    4. The adaptive scheduler scores each task using priority, recent activity and time since last scan.
    5. Both schedulers use the same scan budget and are evaluated using coverage, activity-hit rate, revisit interval and budget use.
    """)

st.warning("Known limitation: this is an educational software simulation using generated sample data. It does not receive, classify, jam, intercept or transmit real RF signals. Results may change with the random seed and score weights, and wider testing is still pending.")
