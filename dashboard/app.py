"""Main Streamlit Web Application: AI Cluster Scheduler Dashboard.

An interactive visual simulation and benchmarking tool for parallel job
scheduling on heterogeneous clusters (CPUs + GPUs).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Add project root to sys.path so modules can be imported directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.components import (
    create_comparison_charts,
    create_gantt_chart,
    create_utilization_chart,
    get_custom_css,
    render_action_banner,
    render_comparison_table,
    render_processor_cards,
    render_queue_cards,
)
from dashboard.simulator import (
    AVAILABLE_POLICIES,
    run_all_baselines,
    run_simulation,
)
from sim_env.scenarios import SCENARIOS

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Cluster Scheduler | Parallel Job Scheduling Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject custom CSS
st.html(get_custom_css())


# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
if "step_idx" not in st.session_state:
    st.session_state.step_idx = 0
if "is_playing" not in st.session_state:
    st.session_state.is_playing = False
if "_need_advance" not in st.session_state:
    st.session_state._need_advance = False
if "current_sim_key" not in st.session_state:
    st.session_state.current_sim_key = ""
if "bench_key" not in st.session_state:
    st.session_state.bench_key = ""


# -----------------------------------------------------------------------------
# Sidebar: Configuration & Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Simulation Controls")

    # Policy Selector
    policy_names = list(AVAILABLE_POLICIES.keys())
    selected_policy = st.selectbox(
        "Scheduling Policy / Agent",
        options=policy_names,
        index=0,  # Default: EASY Backfilling
        help="Select the scheduling policy or baseline algorithm to evaluate.",
    )

    # Scenario Selector
    scenario_names = list(SCENARIOS.keys())
    selected_scenario = st.selectbox(
        "Workload Scenario Preset",
        options=scenario_names,
        index=0,
        format_func=lambda k: f"{k} — {SCENARIOS[k][0][:35]}...",
        help="Select a predefined scenario configuration from sim_env/scenarios.py.",
    )
    st.caption(f"📌 {SCENARIOS[selected_scenario][0]}")

    st.markdown("---")
    st.markdown("### 🎲 Workload & Hardware")

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        seed = st.number_input("Random Seed", min_value=0, max_value=999, value=2, step=1)
    with col_s2:
        override_jobs = st.checkbox("Override Jobs", value=False)

    n_jobs = None
    if override_jobs:
        n_jobs = st.number_input("Initial Jobs", min_value=1, max_value=50, value=10, step=1)

    with st.expander("Cluster Configuration", expanded=False):
        n_cpus = st.number_input("CPUs Count", min_value=1, max_value=8, value=4, step=1)
        n_gpus = st.number_input("GPUs Count", min_value=0, max_value=4, value=2, step=1)
        st.caption("Default: 4 CPUs + 2 GPUs (Heterogeneous cluster setup).")

    # Simulation engine cache
    sim_key = f"{selected_policy}_{selected_scenario}_{seed}_{n_jobs}_{n_cpus}_{n_gpus}"
    if st.session_state.current_sim_key != sim_key:
        st.session_state.sim_result = run_simulation(
            policy_name=selected_policy,
            scenario_name=selected_scenario,
            seed=int(seed),
            n_cpus=int(n_cpus),
            n_gpus=int(n_gpus),
            n_jobs=int(n_jobs) if n_jobs is not None else None,
        )
        st.session_state.current_sim_key = sim_key
        st.session_state.step_idx = 0
        st.session_state.is_playing = False

    sim_result = st.session_state.sim_result
    total_steps = sim_result.total_steps

    # Auto-play advance logic: runs strictly BEFORE slider widget is instantiated
    if st.session_state.is_playing and st.session_state.get("_need_advance", False):
        st.session_state._need_advance = False
        if st.session_state.step_idx < total_steps:
            st.session_state.step_idx += 1
        else:
            st.session_state.is_playing = False

    st.markdown("---")
    st.markdown("### ⏯️ Playback Engine")

    def on_reset():
        st.session_state.step_idx = 0
        st.session_state.is_playing = False
        st.session_state._need_advance = False

    def on_prev():
        st.session_state.step_idx = max(0, st.session_state.step_idx - 1)
        st.session_state.is_playing = False
        st.session_state._need_advance = False

    def on_next():
        st.session_state.step_idx = min(total_steps, st.session_state.step_idx + 1)
        st.session_state.is_playing = False
        st.session_state._need_advance = False

    def on_toggle_play():
        if st.session_state.step_idx >= total_steps:
            st.session_state.step_idx = 0
        st.session_state.is_playing = not st.session_state.is_playing
        st.session_state._need_advance = False

    def on_slider_change():
        st.session_state.is_playing = False
        st.session_state._need_advance = False

    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        st.button("⏮ Reset", on_click=on_reset, width="stretch")
    with row1_c2:
        btn_label = "⏸ Pause" if st.session_state.is_playing else "▶ Play"
        st.button(btn_label, on_click=on_toggle_play, width="stretch")

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        st.button("◀ Step", on_click=on_prev, width="stretch")
    with row2_c2:
        st.button("Step ▶", on_click=on_next, width="stretch")

    st.slider(
        "Time Step Scrubbing",
        min_value=0,
        max_value=total_steps,
        key="step_idx",
        on_change=on_slider_change,
        help="Jump to any discrete time step during the scheduling episode.",
    )

    speed = st.slider(
        "Playback Speed (sec / tick)",
        min_value=0.05,
        max_value=1.5,
        value=0.4,
        step=0.05,
    )

    st.markdown("---")
    st.markdown(
        """
        <div style="font-size: 0.75rem; color: #64748b; line-height: 1.4;">
            <strong>AI Parallel Job Scheduler</strong><br>
            Supervisors: Dr. Zur Luria & Dr. Efraim<br>
            Developers: Mohammad Tbakhy & Omar Aqel
        </div>
        """,
        unsafe_allow_html=True,
    )


# Safely retrieve current step snapshot
curr_step = min(st.session_state.step_idx, total_steps)
snapshot = sim_result.steps[curr_step]


# -----------------------------------------------------------------------------
# Main Dashboard Header
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
        <div>
            <h1 style="margin: 0; font-size: 1.85rem; font-weight: 800; color: #f8fafc;">
                ⚡ AI Parallel Job Scheduling in Heterogeneous Clusters
            </h1>
            <p style="margin: 4px 0 0 0; color: #94a3b8; font-size: 0.95rem;">
                Scenario: <strong>{selected_scenario}</strong> | Policy: <strong>{selected_policy}</strong>
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Top Metrics Bar
# -----------------------------------------------------------------------------
m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)

with m_col1:
    rew_color = "#4ade80" if snapshot.cumulative_reward >= 0 else "#f87171"
    st.html(
        f'<div class="metric-container">'
        f'<div class="metric-label">Cumulative Reward</div>'
        f'<div class="metric-value" style="color: {rew_color};">{snapshot.cumulative_reward:+.1f}</div>'
        f'<div class="metric-sub">Step: {snapshot.reward_this_step:+.1f}</div>'
        f'</div>'
    )

with m_col2:
    st.html(
        f'<div class="metric-container">'
        f'<div class="metric-label">Elapsed Makespan</div>'
        f'<div class="metric-value">{snapshot.sim_time} <span style="font-size: 0.85rem; color: #94a3b8;">/ {sim_result.makespan}s</span></div>'
        f'<div class="metric-sub">Step {curr_step} of {total_steps}</div>'
        f'</div>'
    )

with m_col3:
    st.html(
        f'<div class="metric-container">'
        f'<div class="metric-label">Mean Wait Time (W̄)</div>'
        f'<div class="metric-value">{snapshot.avg_wait_time:.2f} <span style="font-size: 0.85rem; color: #94a3b8;">s</span></div>'
        f'<div class="metric-sub">Exact per-job wait average</div>'
        f'</div>'
    )

with m_col4:
    mis_color = "#4ade80" if snapshot.total_misallocations == 0 else "#f87171"
    mis_icon = "✅" if snapshot.total_misallocations == 0 else "⚠️"
    st.html(
        f'<div class="metric-container">'
        f'<div class="metric-label">Misallocations</div>'
        f'<div class="metric-value" style="color: {mis_color};">{mis_icon} {snapshot.total_misallocations}</div>'
        f'<div class="metric-sub">GPU jobs placed on CPU</div>'
        f'</div>'
    )

with m_col5:
    st.html(
        f'<div class="metric-container">'
        f'<div class="metric-label">Jobs Processed</div>'
        f'<div class="metric-value">{snapshot.jobs_completed} <span style="font-size: 0.85rem; color: #94a3b8;">/ {sim_result.total_jobs}</span></div>'
        f'<div class="metric-sub">{snapshot.jobs_remaining} waiting | {snapshot.total_jobs_arrived} arrived</div>'
        f'</div>'
    )

st.html("<div style='margin-bottom: 12px;'></div>")


# -----------------------------------------------------------------------------
# Main Tabs View
# -----------------------------------------------------------------------------
tab_live, tab_bench, tab_arch = st.tabs(
    [
        "🖥️ Live Cluster Execution",
        "📊 Multi-Policy Benchmark Tournament",
        "🎓 Project Architecture & MDP Spec",
    ]
)

# -----------------------------------------------------------------------------
# TAB 1: Live Cluster Execution
# -----------------------------------------------------------------------------
with tab_live:
    st.html(
        render_action_banner(
            snapshot.action_type,
            snapshot.action_desc,
            snapshot.reward_this_step,
        )
    )

    st.markdown(f"### 🎛️ Cluster Hardware Status ({n_cpus} CPUs + {n_gpus} GPUs)")
    st.html(render_processor_cards(snapshot.machines))

    st.markdown(f"### 📋 Active Job Queue ({snapshot.jobs_remaining} jobs remaining)")
    st.html(render_queue_cards(snapshot.queue))

    st.html("<div style='margin-bottom: 16px;'></div>")

    col_gantt, col_util = st.columns([1.6, 1.0])

    with col_gantt:
        gantt_fig = create_gantt_chart(
            snapshot.gantt_records,
            current_time=snapshot.sim_time,
            max_time=sim_result.makespan,
            n_machines=sim_result.n_cpus + sim_result.n_gpus,
        )
        st.plotly_chart(gantt_fig, width="stretch")

    with col_util:
        util_fig = create_utilization_chart(
            sim_result.time_series,
            current_step=curr_step,
        )
        st.plotly_chart(util_fig, width="stretch")


# -----------------------------------------------------------------------------
# TAB 2: Multi-Policy Benchmark Tournament
# -----------------------------------------------------------------------------
with tab_bench:
    st.markdown("### 🏆 Head-to-Head Policy Tournament")
    st.markdown(
        f"Evaluating all policies on scenario **`{selected_scenario}`** (Seed `{seed}`, "
        f"`{n_cpus}` CPUs + `{n_gpus}` GPUs):"
    )

    bench_key = f"bench_{selected_scenario}_{seed}_{n_cpus}_{n_gpus}_{n_jobs}"
    if st.session_state.bench_key != bench_key:
        with st.spinner("Simulating all baseline policies..."):
            st.session_state.bench_results = run_all_baselines(
                scenario_name=selected_scenario,
                seed=int(seed),
                n_cpus=int(n_cpus),
                n_gpus=int(n_gpus),
                n_jobs=int(n_jobs) if n_jobs is not None else None,
            )
            st.session_state.bench_key = bench_key

    all_results = st.session_state.bench_results

    st.html(render_comparison_table(all_results))

    comp_fig = create_comparison_charts(all_results)
    st.plotly_chart(comp_fig, width="stretch")

    st.info(
        """
        💡 **Benchmark Analysis:**
        * **Zero Misallocations:** **EASY Backfilling** and **Type-Aware Greedy** strictly protect hardware affinity (0 misallocations), preventing the heavy -5 penalty (and 3x slowdown in `slow_misallocation` / `realistic` scenarios).
        * **Makespan Advantage:** **EASY Backfilling** utilizes otherwise idle CPU cores by backfilling small CPU jobs while a GPU job waits for its reservation time.
        """
    )


# -----------------------------------------------------------------------------
# TAB 3: Project Architecture & MDP Spec
# -----------------------------------------------------------------------------
with tab_arch:
    st.markdown(
        """
        ### 📖 Project Architecture & Mathematical Formulation

        #### 1. Executive Summary
        This project investigates parallel job scheduling on heterogeneous computing clusters (CPUs + GPUs)
        using Deep Reinforcement Learning and production baselines.
        Supervised by **Dr. Zur Luria & Dr. Efraim**, developed by **Mohammad Tbakhy & Omar Aqel**.

        #### 2. Markov Decision Process (MDP)
        The cluster scheduling environment is formalized as a discrete-time MDP $(S, A, P, R, \\gamma)$:
        * **State ($S_t$):**
          * Processor occupancy: `machine_busy` $\\in \\{0, 1\\}^M$ ($M = 6$).
          * Processor remaining time: `machine_time_to_completion` $\\in [0, 100]^M$.
          * Visible queue prefix: `job_exec_time`, `job_type`, `job_wait_time` for top $K = 10$ jobs, plus true `queue_length`.
        * **Action ($A_t$):**
          * Discrete space of size $(K \\times M) + 1 = 61$.
          * Actions $0 \\dots 59$: Assign job $j$ to processor $m$ (with `action_masks()` validity support).
          * Action $60$: Explicit `WAIT` (hold allocations for 1 time unit).
        * **Reward Function ($R_t$):**
          $$R_t = -1.0 \\cdot N_{\\text{waiting}} + 10.0 \\cdot N_{\\text{completed}} - 5.0 \\cdot \\mathbf{1}_{\\text{misallocation}}$$
        """
    )


# -----------------------------------------------------------------------------
# Playback Auto-Advance Loop
# -----------------------------------------------------------------------------
if st.session_state.is_playing:
    if st.session_state.step_idx < total_steps:
        time.sleep(speed)
        st.session_state._need_advance = True
        st.rerun()
    else:
        st.session_state.is_playing = False
        st.session_state._need_advance = False
        st.rerun()
