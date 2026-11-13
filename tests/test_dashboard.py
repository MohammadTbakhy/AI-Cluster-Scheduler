"""Tests for dashboard simulation engine, components, and charts."""

from __future__ import annotations

import pytest

from dashboard.components import (
    create_comparison_charts,
    create_gantt_chart,
    create_utilization_chart,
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


@pytest.mark.parametrize("policy_name", list(AVAILABLE_POLICIES.keys()))
def test_run_simulation_all_policies(policy_name: str) -> None:
    """Verify that each policy can be simulated by the dashboard engine without error."""
    result = run_simulation(
        policy_name=policy_name,
        scenario_name="default",
        seed=42,
        n_cpus=4,
        n_gpus=2,
        n_jobs=6,
    )
    assert result.total_jobs == 6
    assert result.total_steps > 0
    assert result.makespan > 0
    assert len(result.steps) == result.total_steps + 1
    assert "sim_time" in result.time_series


@pytest.mark.parametrize("scenario", ["default", "realistic", "gpu_bottleneck"])
def test_run_simulation_scenarios(scenario: str) -> None:
    """Verify that named scenarios run properly through the dashboard engine."""
    result = run_simulation(
        policy_name="EASY Backfilling",
        scenario_name=scenario,
        seed=10,
        n_cpus=4,
        n_gpus=2,
    )
    assert result.total_jobs > 0
    assert result.makespan > 0
    assert result.scenario_name == scenario


def test_run_all_baselines() -> None:
    """Verify tournament execution of all baseline policies."""
    results = run_all_baselines(
        scenario_name="default",
        seed=123,
        n_cpus=2,
        n_gpus=1,
        n_jobs=4,
    )
    assert len(results) == len(AVAILABLE_POLICIES)
    for name, r in results.items():
        assert r.total_jobs == 4
        assert r.makespan > 0


def test_dashboard_components_rendering() -> None:
    """Verify that all HTML and Plotly visual components render properly."""
    result = run_simulation(
        policy_name="EASY Backfilling",
        scenario_name="default",
        seed=1,
        n_cpus=4,
        n_gpus=2,
        n_jobs=5,
    )

    snapshot = result.steps[1]

    # HTML Components
    banner = render_action_banner(snapshot.action_type, snapshot.action_desc, snapshot.reward_this_step)
    assert "<div class=\"action-banner\">" in banner

    cards = render_processor_cards(snapshot.machines)
    assert "<div class=\"processor-grid\">" in cards

    queue = render_queue_cards(snapshot.queue)
    assert "<div class=\"queue-container\"" in queue

    all_res = {"EASY Backfilling": result}
    table = render_comparison_table(all_res)
    assert "<table" in table

    # Plotly Figures
    gantt_fig = create_gantt_chart(snapshot.gantt_records, current_time=snapshot.sim_time, max_time=result.makespan)
    assert gantt_fig is not None

    util_fig = create_utilization_chart(result.time_series, current_step=1)
    assert util_fig is not None

    comp_fig = create_comparison_charts(all_res)
    assert comp_fig is not None
