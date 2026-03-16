"""Matplotlib 3D plots for particle trajectories."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless use
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

from sand_turner.sim.physics import Trajectory


def plot_trajectory(
    trajectory: Trajectory,
    show: bool = False,
) -> plt.Figure:
    """Plot 3D trajectory, height vs time, and top-down XY projection.

    Returns the matplotlib Figure.
    """
    fig = plt.figure(figsize=(16, 5))

    # 1. 3D trajectory
    ax1 = fig.add_subplot(131, projection="3d")
    pos = trajectory.positions
    t = trajectory.times
    colors = plt.cm.viridis(np.linspace(0, 1, len(t)))
    for i in range(len(t) - 1):
        ax1.plot(
            pos[i : i + 2, 0],
            pos[i : i + 2, 1],
            pos[i : i + 2, 2],
            color=colors[i],
            linewidth=1.5,
        )
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.set_title("3D Trajectory")

    # 2. Height vs time
    ax2 = fig.add_subplot(132)
    ax2.plot(t, pos[:, 2], color="#ffd700", linewidth=1.5)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Z (m)")
    ax2.set_title("Height vs Time")
    ax2.grid(True, alpha=0.3)

    # 3. Top-down XY
    ax3 = fig.add_subplot(133)
    ax3.plot(pos[:, 0], pos[:, 1], color="#7ec8e3", linewidth=1, alpha=0.7)
    ax3.plot(pos[0, 0], pos[0, 1], "go", markersize=8, label="start")
    ax3.plot(pos[-1, 0], pos[-1, 1], "ro", markersize=8, label="end")
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Y (m)")
    ax3.set_title("Top-Down (XY)")
    ax3.set_aspect("equal")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    fig.suptitle(
        f"Medium: {trajectory.metadata.get('medium', '?')} | "
        f"Collisions: {trajectory.metadata.get('wall_collisions', '?')}",
        fontsize=10,
    )
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def plot_comparison(
    trajectories: list[Trajectory],
    labels: list[str],
    show: bool = False,
) -> plt.Figure:
    """Side-by-side height-vs-time comparison of multiple trajectories."""
    fig, axes = plt.subplots(1, len(trajectories), figsize=(6 * len(trajectories), 4))
    if len(trajectories) == 1:
        axes = [axes]

    for ax, traj, label in zip(axes, trajectories, labels):
        ax.plot(traj.times, traj.positions[:, 2], linewidth=1.5)
        ax.set_title(label)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Z (m)")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if show:
        plt.show()

    return fig
