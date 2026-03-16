"""Tests for sand_turner.sim visualization modules."""

from __future__ import annotations

import numpy as np
import pytest

from sand_turner.sim.physics import Trajectory


def _make_dummy_trajectory(n: int = 50) -> Trajectory:
    """Create a simple helical trajectory for testing."""
    t = np.linspace(0, 2 * np.pi, n)
    positions = np.column_stack([
        0.03 * np.cos(t),
        0.03 * np.sin(t),
        np.linspace(0.2, 0.05, n),
    ])
    velocities = np.column_stack([
        -0.03 * np.sin(t),
        0.03 * np.cos(t),
        np.full(n, -0.01),
    ])
    b_fields = np.random.default_rng(42).normal(size=(n, 3)) * 0.01
    return Trajectory(
        times=t,
        positions=positions,
        velocities=velocities,
        b_fields=b_fields,
        metadata={"medium": "test", "wall_collisions": 0},
    )


class TestPlotTrajectory:
    def test_plot_trajectory_returns_figure(self):
        from sand_turner.sim.viz_static import plot_trajectory
        traj = _make_dummy_trajectory()
        fig = plot_trajectory(traj)
        import matplotlib.figure
        assert isinstance(fig, matplotlib.figure.Figure)

    def test_plot_trajectory_has_three_axes(self):
        from sand_turner.sim.viz_static import plot_trajectory
        traj = _make_dummy_trajectory()
        fig = plot_trajectory(traj)
        assert len(fig.axes) >= 3


class TestPlotComparison:
    def test_plot_comparison_returns_figure(self):
        from sand_turner.sim.viz_static import plot_comparison
        t1 = _make_dummy_trajectory()
        t2 = _make_dummy_trajectory()
        fig = plot_comparison([t1, t2], labels=["air", "oil"])
        import matplotlib.figure
        assert isinstance(fig, matplotlib.figure.Figure)


class TestGenerateViewer:
    def test_generates_html_file(self, tmp_path):
        from sand_turner.sim.viz_interactive import generate_viewer
        from sand_turner.sim.fields import CoilSetup
        traj = _make_dummy_trajectory()
        cs = CoilSetup()
        out = generate_viewer(traj, cs, output_path=tmp_path / "viewer.html")
        assert out.exists()
        assert out.suffix == ".html"

    def test_html_contains_simulation_data(self, tmp_path):
        from sand_turner.sim.viz_interactive import generate_viewer
        from sand_turner.sim.fields import CoilSetup
        traj = _make_dummy_trajectory()
        cs = CoilSetup()
        out = generate_viewer(traj, cs, output_path=tmp_path / "viewer.html")
        content = out.read_text()
        assert "SIMULATION_DATA" in content
        assert "three" in content.lower() or "THREE" in content

    def test_html_contains_trajectory_data(self, tmp_path):
        from sand_turner.sim.viz_interactive import generate_viewer
        from sand_turner.sim.fields import CoilSetup
        traj = _make_dummy_trajectory()
        cs = CoilSetup()
        out = generate_viewer(traj, cs, output_path=tmp_path / "viewer.html")
        content = out.read_text()
        assert '"positions"' in content
        assert '"times"' in content
