"""Reusable visual UI components, styling, and Plotly charts for the dashboard."""

from __future__ import annotations

from typing import Dict, List

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.simulator import GanttRecord, JobInfo, MachineState, SimulationResult


def clean_html(html_str: str) -> str:
    """Strip all leading and trailing whitespace to eliminate Markdown code-block triggers."""
    return "".join(line.strip() for line in html_str.splitlines() if line.strip())


def get_custom_css() -> str:
    """Return polished custom CSS styling for modern cluster dashboard UI."""
    return clean_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Metric cards styling */
        .metric-container {
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.9) 0%, rgba(15, 23, 42, 0.95) 100%);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 12px;
            padding: 14px 18px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .metric-container:hover {
            transform: translateY(-2px);
            border-color: rgba(59, 130, 246, 0.5);
        }
        .metric-label {
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94a3b8;
            font-weight: 600;
            margin-bottom: 4px;
        }
        .metric-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #f8fafc;
            display: flex;
            align-items: baseline;
            gap: 6px;
        }
        .metric-sub {
            font-size: 0.75rem;
            color: #64748b;
        }

        /* Processor cards grid */
        .processor-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 14px;
            margin-bottom: 20px;
        }
        .proc-card {
            background: #0f172a;
            border-radius: 12px;
            padding: 14px;
            border: 1px solid #334155;
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.2);
            position: relative;
            overflow: hidden;
        }
        .proc-card.cpu {
            border-left: 5px solid #38bdf8;
        }
        .proc-card.gpu {
            border-left: 5px solid #a855f7;
        }
        .proc-card.busy {
            border-color: #3b82f6;
            background: linear-gradient(145deg, #0f172a, #1e293b);
        }
        .proc-card.misallocated {
            border-color: #ef4444 !important;
            border-left: 5px solid #ef4444 !important;
            background: linear-gradient(145deg, #0f172a, rgba(239, 68, 68, 0.2)) !important;
        }

        .proc-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
        }
        .proc-title {
            font-weight: 700;
            font-size: 0.95rem;
            color: #f1f5f9;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .badge {
            font-size: 0.65rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 9999px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .badge-cpu { background: rgba(56, 189, 248, 0.2); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.4); }
        .badge-gpu { background: rgba(168, 85, 247, 0.2); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.4); }
        .badge-busy { background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); }
        .badge-idle { background: rgba(148, 163, 184, 0.15); color: #94a3b8; border: 1px solid rgba(148, 163, 184, 0.3); }
        .badge-misalloc { background: rgba(239, 68, 68, 0.25); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.5); }

        .proc-body {
            margin-top: 6px;
            font-size: 0.85rem;
        }
        .proc-job-title {
            font-weight: 600;
            color: #e2e8f0;
            margin-bottom: 4px;
        }
        .progress-bar-bg {
            width: 100%;
            background-color: #334155;
            height: 6px;
            border-radius: 3px;
            overflow: hidden;
            margin: 8px 0;
        }
        .progress-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #38bdf8, #818cf8);
            border-radius: 3px;
            transition: width 0.3s ease;
        }
        .progress-bar-fill.gpu {
            background: linear-gradient(90deg, #a855f7, #ec4899);
        }
        .progress-bar-fill.misalloc {
            background: #ef4444;
        }

        /* Queue display pills */
        .queue-container {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            padding: 12px;
            background: #0f172a;
            border-radius: 10px;
            border: 1px solid #334155;
            min-height: 56px;
            align-items: center;
        }
        .job-pill {
            display: flex;
            align-items: center;
            gap: 6px;
            background: #1e293b;
            border: 1px solid #475569;
            border-radius: 8px;
            padding: 6px 10px;
            font-size: 0.8rem;
            box-shadow: 0 2px 4px rgba(0,0,0,0.2);
        }
        .job-pill.cpu-job {
            border-left: 3px solid #38bdf8;
        }
        .job-pill.gpu-job {
            border-left: 3px solid #a855f7;
        }
        .job-pill.unobserved {
            opacity: 0.6;
            border-style: dashed;
        }

        /* Action banner */
        .action-banner {
            background: linear-gradient(90deg, #1e293b 0%, #0f172a 100%);
            border-left: 4px solid #3b82f6;
            border-radius: 8px;
            padding: 10px 14px;
            margin-bottom: 15px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.9rem;
            box-shadow: 0 2px 6px rgba(0,0,0,0.15);
        }
        .action-badge {
            font-weight: 700;
            font-size: 0.75rem;
            padding: 3px 8px;
            border-radius: 4px;
            text-transform: uppercase;
        }
        .action-assign { background: #1d4ed8; color: #dbeafe; }
        .action-wait { background: #b45309; color: #fef3c7; }
        .action-invalid { background: #b91c1c; color: #fee2e2; }
        </style>
        """
    )


def render_action_banner(action_type: str, action_desc: str, reward_this_step: float) -> str:
    """HTML banner displaying the action chosen at the current step."""
    badge_class = "action-assign"
    badge_text = "ASSIGN"
    if action_type == "WAIT":
        badge_class = "action-wait"
        badge_text = "WAIT"
    elif action_type == "INVALID":
        badge_class = "action-invalid"
        badge_text = "INVALID"
    elif action_type == "INIT":
        badge_class = "action-assign"
        badge_text = "START"

    rew_color = "#4ade80" if reward_this_step >= 0 else "#f87171"
    rew_text = f"{reward_this_step:+.1f}" if action_type != "INIT" else "0.0"

    html = (
        f'<div class="action-banner">'
        f'<div style="display: flex; align-items: center; gap: 10px;">'
        f'<span class="action-badge {badge_class}">{badge_text}</span>'
        f'<span style="color: #f1f5f9; font-weight: 500;">{action_desc}</span>'
        f'</div>'
        f'<div style="color: #94a3b8; font-size: 0.85rem;">'
        f'Step Reward: <strong style="color: {rew_color}; font-size: 0.95rem;">{rew_text}</strong>'
        f'</div>'
        f'</div>'
    )
    return clean_html(html)


def render_processor_cards(machines: List[MachineState]) -> str:
    """Generate HTML visual cards for all 6 processors."""
    html_cards = []
    for m in machines:
        is_cpu = m.type_name == "CPU"
        card_type = "cpu" if is_cpu else "gpu"
        icon = "⚡" if is_cpu else "🚀"
        type_badge = f'<span class="badge badge-{card_type}">{m.type_name}</span>'

        if m.is_busy:
            status_badge = '<span class="badge badge-busy">BUSY</span>'
            busy_class = "busy"
            if m.is_misallocated:
                status_badge += ' <span class="badge badge-misalloc">MISALLOC</span>'
                busy_class += " misallocated"

            progress_pct = 0.0
            if m.total_exec > 0:
                progress_pct = max(0.0, min(100.0, ((m.total_exec - m.ttc) / m.total_exec) * 100.0))

            fill_class = "misalloc" if m.is_misallocated else card_type
            affinity_color = "#38bdf8" if m.job_type_name == "CPU-heavy" else "#c084fc"

            job_detail = (
                f'<div class="proc-job-title">Running Job #{m.job_id}</div>'
                f'<div style="color: #94a3b8; font-size: 0.78rem;">Affinity: <strong style="color: {affinity_color};">{m.job_type_name}</strong></div>'
                f'<div class="progress-bar-bg"><div class="progress-bar-fill {fill_class}" style="width: {progress_pct:.0f}%;"></div></div>'
                f'<div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #94a3b8;">'
                f'<span>TTC: <strong style="color: #f8fafc;">{m.ttc:.0f}s</strong></span>'
                f'<span>Total: {m.total_exec:.0f}s</span>'
                f'</div>'
            )
        else:
            status_badge = '<span class="badge badge-idle">IDLE</span>'
            busy_class = ""
            job_detail = (
                '<div style="color: #64748b; font-size: 0.82rem; padding: 12px 0; text-align: center;">Processor Available</div>'
                '<div class="progress-bar-bg"><div class="progress-bar-fill" style="width: 0%;"></div></div>'
                '<div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #64748b;"><span>Ready</span><span>0s</span></div>'
            )

        card_html = (
            f'<div class="proc-card {card_type} {busy_class}">'
            f'<div class="proc-header">'
            f'<div class="proc-title"><span>{icon}</span> {m.name}</div>'
            f'<div>{type_badge} {status_badge}</div>'
            f'</div>'
            f'<div class="proc-body">{job_detail}</div>'
            f'</div>'
        )
        html_cards.append(card_html)

    return clean_html(f'<div class="processor-grid">{"".join(html_cards)}</div>')


def render_queue_cards(queue: List[JobInfo]) -> str:
    """Generate HTML visual representation of the active job queue."""
    if not queue:
        return clean_html(
            '<div class="queue-container" style="justify-content: center; color: #4ade80;">'
            '✨ Job Queue is Empty! All workload tasks have been dispatched.'
            '</div>'
        )

    pills = []
    for j in queue:
        is_cpu = j.job_type_name == "CPU-heavy"
        type_class = "cpu-job" if is_cpu else "gpu-job"
        type_color = "#38bdf8" if is_cpu else "#c084fc"
        type_icon = "🖥️" if is_cpu else "⚡"
        obs_class = "" if j.is_observed else "unobserved"
        obs_badge = "" if j.is_observed else ' <span style="font-size:0.65rem; color:#f59e0b;">[Queued]</span>'

        pill = (
            f'<div class="job-pill {type_class} {obs_class}" title="Job #{j.job_id}: {j.job_type_name}, Exec: {j.exec_time:.0f}s, Waited: {j.wait_time:.0f}s">'
            f'<span style="font-weight: 700; color: #f1f5f9;">#{j.job_id}</span>'
            f'<span style="color: {type_color}; font-size: 0.75rem;">{type_icon} {j.job_type_name}</span>'
            f'<span style="color: #94a3b8; font-size: 0.75rem; background: #0f172a; padding: 1px 5px; border-radius: 4px;">⏱️ {j.exec_time:.0f}s</span>'
            f'<span style="color: #cbd5e1; font-size: 0.72rem;">⏳ {j.wait_time:.0f}s</span>'
            f'{obs_badge}'
            f'</div>'
        )
        pills.append(pill)

    return clean_html(f'<div class="queue-container">{"".join(pills)}</div>')


def render_comparison_table(results: Dict[str, SimulationResult]) -> str:
    """Generate modern, responsive HTML benchmark summary table without pandas."""
    policies = list(results.keys())
    if not policies:
        return ""

    min_makespan = min(results[p].makespan for p in policies)
    max_reward = max(results[p].total_reward for p in policies)
    min_wait = min(results[p].avg_wait for p in policies)

    rows_html = []
    for p_name, r in results.items():
        is_best_makespan = r.makespan == min_makespan
        mk_badge = (
            f"<span style='color:#10b981; font-weight:700;'>🏆 {r.makespan}s</span>"
            if is_best_makespan
            else f"<span>{r.makespan}s</span>"
        )

        is_best_reward = r.total_reward == max_reward
        rew_color = "#10b981" if is_best_reward else ("#38bdf8" if r.total_reward >= 0 else "#ef4444")
        rew_badge = f"<strong style='color:{rew_color};'>{r.total_reward:+.1f}</strong>"

        is_best_wait = abs(r.avg_wait - min_wait) < 0.01
        wait_badge = (
            f"<span style='color:#10b981; font-weight:600;'>{r.avg_wait:.2f}s</span>"
            if is_best_wait
            else f"<span>{r.avg_wait:.2f}s</span>"
        )

        if r.misallocations == 0:
            mis_badge = "<span style='background:rgba(16,185,129,0.2); color:#34d399; padding:2px 8px; border-radius:6px; font-weight:700; font-size:0.8rem;'>✅ 0 Safe</span>"
        else:
            mis_badge = f"<span style='background:rgba(239,68,68,0.25); color:#f87171; padding:2px 8px; border-radius:6px; font-weight:700; font-size:0.8rem;'>⚠️ {r.misallocations}</span>"

        done_badge = (
            "<span style='color:#10b981; font-weight:600;'>100% (Done)</span>"
            if r.terminated
            else "<span style='color:#f59e0b;'>Partial</span>"
        )

        row = (
            f'<tr style="border-bottom: 1px solid rgba(51, 65, 85, 0.4);">'
            f'<td style="padding: 12px 16px; font-weight: 600; color: #f8fafc;">{p_name}</td>'
            f'<td style="padding: 12px 16px; text-align: center;">{mk_badge}</td>'
            f'<td style="padding: 12px 16px; text-align: center;">{rew_badge}</td>'
            f'<td style="padding: 12px 16px; text-align: center;">{wait_badge}</td>'
            f'<td style="padding: 12px 16px; text-align: center;">{mis_badge}</td>'
            f'<td style="padding: 12px 16px; text-align: center;">{done_badge}</td>'
            f'</tr>'
        )
        rows_html.append(row)

    table_html = (
        f'<div style="overflow-x: auto; margin: 15px 0 20px 0;">'
        f'<table style="width: 100%; border-collapse: collapse; background: #0f172a; border-radius: 12px; overflow: hidden; border: 1px solid #334155; font-size: 0.88rem;">'
        f'<thead>'
        f'<tr style="background: #1e293b; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; font-size: 0.75rem; border-bottom: 1px solid #334155;">'
        f'<th style="padding: 12px 16px; text-align: left;">Policy / Algorithm</th>'
        f'<th style="padding: 12px 16px; text-align: center;">Makespan ⏱️</th>'
        f'<th style="padding: 12px 16px; text-align: center;">Total Reward 🏆</th>'
        f'<th style="padding: 12px 16px; text-align: center;">Avg Wait (s) ⏳</th>'
        f'<th style="padding: 12px 16px; text-align: center;">Misallocations ⚠️</th>'
        f'<th style="padding: 12px 16px; text-align: center;">Status ✅</th>'
        f'</tr>'
        f'</thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        f'</table>'
        f'</div>'
    )
    return clean_html(table_html)


def create_gantt_chart(
    gantt_records: List[GanttRecord],
    current_time: int,
    max_time: int,
    n_machines: int = 6,
) -> go.Figure:
    """Generate an interactive Plotly Gantt / timeline chart for parallel job execution."""
    fig = go.Figure()

    machine_labels = [
        f"CPU {i}" if i < 4 else f"GPU {i}" for i in range(n_machines)
    ]
    y_categories = machine_labels[::-1]

    colors = {
        "CPU-heavy": "#38bdf8",
        "GPU-heavy": "#a855f7",
        "Misallocated": "#ef4444",
    }

    added_traces = set()

    for rec in gantt_records:
        if rec.is_misallocated:
            bar_color = colors["Misallocated"]
            legend_group = "Misallocated (GPU on CPU)"
        elif rec.job_type_name == "GPU-heavy":
            bar_color = colors["GPU-heavy"]
            legend_group = "GPU-heavy Job"
        else:
            bar_color = colors["CPU-heavy"]
            legend_group = "CPU-heavy Job"

        show_legend = legend_group not in added_traces
        if show_legend:
            added_traces.add(legend_group)

        hover_info = (
            f"<b>Job #{rec.job_id}</b> ({rec.job_type_name})<br>"
            f"Machine: {rec.machine_name}<br>"
            f"Start Time: t={rec.start_time:.0f}<br>"
            f"End Time: t={rec.end_time:.0f} (Duration: {rec.duration:.0f}s)<br>"
            f"Queue Wait: {rec.wait_time:.0f} ticks<br>"
            f"Misallocated: {'⚠️ YES (-5 penalty)' if rec.is_misallocated else 'No (Optimal)'}"
        )

        is_running_now = (rec.start_time <= current_time < rec.end_time)
        border_width = 2 if is_running_now else 1
        border_color = "#ffffff" if is_running_now else "rgba(255,255,255,0.2)"

        fig.add_trace(
            go.Bar(
                name=legend_group,
                y=[rec.machine_name],
                x=[rec.duration],
                base=[rec.start_time],
                orientation="h",
                marker=dict(
                    color=bar_color,
                    line=dict(color=border_color, width=border_width),
                    opacity=0.95 if is_running_now else 0.75,
                ),
                text=f"J#{rec.job_id}",
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#ffffff", size=11, family="Inter"),
                hoverinfo="text",
                hovertext=hover_info,
                legendgroup=legend_group,
                showlegend=show_legend,
            )
        )

    fig.add_vline(
        x=current_time,
        line_width=2.5,
        line_dash="dash",
        line_color="#fbbf24",
        annotation_text=f"Current: t={current_time}",
        annotation_position="top right",
        annotation_font=dict(color="#fbbf24", size=11),
    )

    fig.update_layout(
        title=dict(
            text=f"Cluster Schedule Gantt Timeline (t={current_time} of {max_time})",
            font=dict(size=15, color="#f8fafc"),
        ),
        barmode="overlay",
        xaxis=dict(
            title="Simulation Time (Discrete Ticks)",
            range=[-0.5, max(max_time + 1, 15)],
            gridcolor="rgba(255,255,255,0.08)",
            tickmode="linear",
            tick0=0,
            dtick=2 if max_time <= 30 else 5,
            color="#94a3b8",
        ),
        yaxis=dict(
            categoryorder="array",
            categoryarray=y_categories,
            gridcolor="rgba(255,255,255,0.08)",
            color="#f1f5f9",
        ),
        height=320,
        margin=dict(l=70, r=20, t=45, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.4)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10, color="#94a3b8"),
        ),
    )
    return fig


def create_utilization_chart(time_series: dict, current_step: int) -> go.Figure:
    """Generate live hardware utilization line/area chart over time."""
    fig = go.Figure()

    steps = time_series.get("step", [])
    sim_time = time_series.get("sim_time", steps)
    cpu_util = time_series.get("cpu_util", [])
    gpu_util = time_series.get("gpu_util", [])
    cluster_util = time_series.get("cluster_util", [])

    fig.add_trace(
        go.Scatter(
            x=sim_time,
            y=cpu_util,
            mode="lines",
            name="CPU Utilization %",
            line=dict(color="#38bdf8", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sim_time,
            y=gpu_util,
            mode="lines",
            name="GPU Utilization %",
            line=dict(color="#a855f7", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(168, 85, 247, 0.12)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sim_time,
            y=cluster_util,
            mode="lines",
            name="Total Cluster %",
            line=dict(color="#10b981", width=1.5, dash="dot"),
        )
    )

    curr_time_val = sim_time[current_step] if current_step < len(sim_time) else current_step

    fig.add_vline(
        x=curr_time_val,
        line_width=2,
        line_dash="dash",
        line_color="#fbbf24",
    )

    fig.update_layout(
        title=dict(
            text="Processor Utilization Over Time",
            font=dict(size=14, color="#f8fafc"),
        ),
        xaxis=dict(
            title="Time (ticks)",
            gridcolor="rgba(255,255,255,0.08)",
            color="#94a3b8",
        ),
        yaxis=dict(
            title="Utilization %",
            range=[0, 105],
            gridcolor="rgba(255,255,255,0.08)",
            color="#94a3b8",
            ticksuffix="%",
        ),
        height=260,
        margin=dict(l=50, r=20, t=40, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.4)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10, color="#94a3b8"),
        ),
    )
    return fig


def create_comparison_charts(results: Dict[str, SimulationResult]) -> go.Figure:
    """Generate comparative subplots for all baseline policies."""
    policies = list(results.keys())
    makespans = [results[p].makespan for p in policies]
    rewards = [results[p].total_reward for p in policies]
    avg_waits = [results[p].avg_wait for p in policies]
    misallocs = [results[p].misallocations for p in policies]

    short_names = [p.split(" ")[0] for p in policies]

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Makespan (Lower is Better ⏱️)",
            "Cumulative Reward (Higher is Better 🏆)",
            "Average Job Wait Time (Lower is Better ⏳)",
            "Misallocations (Lower is Better ⚠️)",
        ),
        vertical_spacing=0.22,
        horizontal_spacing=0.12,
    )

    palette = ["#10b981", "#3b82f6", "#6366f1", "#f59e0b", "#ef4444"]

    fig.add_trace(
        go.Bar(
            x=short_names,
            y=makespans,
            marker_color=palette[: len(policies)],
            text=[f"{v}s" for v in makespans],
            textposition="auto",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=short_names,
            y=rewards,
            marker_color=palette[: len(policies)],
            text=[f"{v:+.1f}" for v in rewards],
            textposition="auto",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Bar(
            x=short_names,
            y=avg_waits,
            marker_color=palette[: len(policies)],
            text=[f"{v:.2f}s" for v in avg_waits],
            textposition="auto",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=short_names,
            y=misallocs,
            marker_color=["#10b981" if m == 0 else "#ef4444" for m in misallocs],
            text=[f"{v}" for v in misallocs],
            textposition="auto",
            showlegend=False,
        ),
        row=2,
        col=2,
    )

    fig.update_layout(
        height=520,
        margin=dict(l=30, r=20, t=50, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)", color="#94a3b8")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", color="#94a3b8")

    return fig
