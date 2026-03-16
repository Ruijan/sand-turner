"""CLI entry point for the electromagnetic particle simulator.

Usage:
    python -m sand_turner.sim
    python -m sand_turner.sim --media air silicone_1000
    python -m sand_turner.sim --viewer
    python -m sand_turner.sim --plot --viewer --duration 10
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from sand_turner.sim.fields import CoilSetup
from sand_turner.sim.media import Medium
from sand_turner.sim.physics import Particle, simulate


_MEDIA_PRESETS = {
    "air": Medium.air,
    "water": Medium.water,
    "silicone_100": Medium.silicone_oil_100,
    "silicone_1000": Medium.silicone_oil_1000,
    "silicone_10000": Medium.silicone_oil_10000,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sand_turner.sim",
        description="Simulate ferromagnetic particle trajectories in the Sand-Turner vessel.",
    )

    # Coil parameters
    p.add_argument("--coil-radius", type=float, default=0.025, help="Coil radius in meters")
    p.add_argument("--turns", type=int, default=100, help="Wire turns per coil")
    p.add_argument("--current", type=float, default=1.0, help="Peak current in Amps")
    p.add_argument("--rotation-freq", type=float, default=1.0, help="Rotation frequency in Hz")
    p.add_argument("--vertical-phase", type=float, default=0.0, help="Vertical phase offset in rad/level")
    p.add_argument("--n-levels", type=int, default=5, help="Coils per pillar")

    # Vessel
    p.add_argument("--vessel-radius", type=float, default=0.06, help="Vessel radius in meters")
    p.add_argument("--vessel-height", type=float, default=0.25, help="Vessel height in meters")

    # Particle
    p.add_argument("--particle-radius", type=float, default=50e-6, help="Particle radius in meters")
    p.add_argument("--particle-density", type=float, default=7874.0, help="Particle density in kg/m³")
    p.add_argument("--magnetization", type=float, default=1.7e6, help="Saturation magnetization in A/m")

    # Simulation
    p.add_argument("--duration", type=float, default=5.0, help="Simulation duration in seconds")
    p.add_argument("--max-step", type=float, default=1e-3, help="Max integrator step size")

    # Media
    p.add_argument(
        "--media",
        nargs="+",
        default=["silicone_1000"],
        choices=list(_MEDIA_PRESETS.keys()),
        help="Fluid media to simulate (space-separated for comparison)",
    )

    # Output
    p.add_argument("--plot", action="store_true", help="Show Matplotlib plots")
    p.add_argument("--viewer", action="store_true", help="Open interactive 3D viewer")
    p.add_argument("--save-plot", type=str, default=None, help="Save plot to file")
    p.add_argument("--save-viewer", type=str, default=None, help="Save viewer HTML to file")

    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    coil_setup = CoilSetup(
        coil_radius=args.coil_radius,
        coil_turns=args.turns,
        max_current=args.current,
        rotation_freq=args.rotation_freq,
        vertical_phase=args.vertical_phase,
        n_levels=args.n_levels,
        vessel_radius=args.vessel_radius,
        vessel_height=args.vessel_height,
    )

    particle = Particle(
        radius=args.particle_radius,
        density=args.particle_density,
        magnetization=args.magnetization,
    )

    trajectories = []
    labels = []

    for media_name in args.media:
        medium = _MEDIA_PRESETS[media_name]()
        print(f"Simulating in {medium.name} for {args.duration}s...")
        traj = simulate(
            coil_setup, particle, medium,
            t_span=args.duration,
            max_step=args.max_step,
        )
        trajectories.append(traj)
        labels.append(medium.name)
        print(
            f"  Done: {len(traj.times)} steps, "
            f"{traj.metadata['wall_collisions']} wall collisions"
        )

    # Default to --plot if neither --plot nor --viewer specified
    if not args.plot and not args.viewer:
        args.plot = True

    if args.plot:
        from sand_turner.sim.viz_static import plot_trajectory, plot_comparison
        if len(trajectories) == 1:
            fig = plot_trajectory(trajectories[0], show=True)
        else:
            fig = plot_comparison(trajectories, labels, show=True)
        if args.save_plot:
            fig.savefig(args.save_plot, dpi=150)
            print(f"Plot saved to {args.save_plot}")

    if args.viewer:
        from sand_turner.sim.viz_interactive import generate_viewer
        out_path = args.save_viewer or "sim_viewer.html"
        path = generate_viewer(
            trajectories[0], coil_setup,
            output_path=out_path,
            open_browser=True,
        )
        print(f"Viewer saved to {path}")
