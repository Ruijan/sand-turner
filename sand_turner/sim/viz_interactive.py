"""Interactive 3D viewer generation using Three.js.

Produces a self-contained HTML file that renders the simulation
trajectory in an interactive 3D scene.
"""

from __future__ import annotations

import json
import math
import webbrowser
from pathlib import Path

import numpy as np

from sand_turner.sim.fields import CoilSetup
from sand_turner.sim.physics import Trajectory

_TEMPLATE_PATH = Path(__file__).parent / "viewer.html"


def generate_viewer(
    trajectory: Trajectory,
    coil_setup: CoilSetup,
    output_path: str | Path = "sim_viewer.html",
    open_browser: bool = False,
) -> Path:
    """Generate a self-contained HTML viewer for a simulation trajectory."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Compute pillar positions for rendering
    pillar_positions = []
    for k in range(coil_setup.n_pillars):
        angle = 2 * math.pi * k / coil_setup.n_pillars
        px = (coil_setup.vessel_radius + coil_setup.coil_radius) * math.cos(angle)
        py = (coil_setup.vessel_radius + coil_setup.coil_radius) * math.sin(angle)
        pillar_positions.append([float(px), float(py)])

    sim_data = {
        "times": trajectory.times.tolist(),
        "positions": trajectory.positions.tolist(),
        "velocities": trajectory.velocities.tolist(),
        "b_fields": trajectory.b_fields.tolist(),
        "metadata": _serialize_metadata(trajectory.metadata),
        "coil_setup": {
            "vessel_radius": coil_setup.vessel_radius,
            "vessel_height": coil_setup.vessel_height,
            "pillar_positions": pillar_positions,
            "n_levels": coil_setup.n_levels,
        },
    }

    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    data_json = json.dumps(sim_data)
    html = template.replace(
        "/* __SIMULATION_DATA__ */",
        f"window.SIMULATION_DATA = {data_json};",
    )

    out.write_text(html, encoding="utf-8")

    if open_browser:
        webbrowser.open(f"file://{out.resolve()}")

    return out.resolve()


def _serialize_metadata(metadata: dict) -> dict:
    """Convert metadata values to JSON-safe types."""
    result = {}
    for k, v in metadata.items():
        if isinstance(v, np.ndarray):
            result[k] = v.tolist()
        elif isinstance(v, dict):
            result[k] = _serialize_metadata(v)
        elif isinstance(v, (list, tuple)):
            result[k] = [
                x.tolist() if isinstance(x, np.ndarray) else x for x in v
            ]
        else:
            result[k] = v
    return result
