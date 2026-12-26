"""Check the released checkpoints for inversions on the cantilever example.

    python -m examples.beam_inversion --repeats 20
    python -m examples.beam_inversion --output outputs/beam-demo --video

Run the original beam-stiffness-ratio scene at its configured budget and at
five iterations per step. Count runs with at least one inverted tetrahedron
and compare the tip positions across repeats of the same checkpoint.
This is a diagnostic, not a deterministic pass/fail test.
The optional tetrahedral wireframe replay needs Pillow, DejaVu Sans and FFmpeg.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

from infer import load_plan_and_scene, run_rollout
from nedo.config import resolve_device

ROOT = Path(__file__).resolve().parents[1]
BEAM = ROOT / "examples/configs/beam-stiffness-ratio.yaml"


def volume_ratios(positions, tets):
    def volumes(x):
        corners = x.astype(np.float64)[tets]
        return np.linalg.det(corners[:, 1:] - corners[:, :1])

    rest = volumes(positions[0])
    if not np.all(rest > 0):
        raise ValueError("Expected positive rest volumes")
    return np.stack([volumes(x) / rest for x in positions])


def measure(path, date, dest, tets, sections):
    run_rollout(path, ROOT / f"checkpoints/{date}.pt", dest)
    with np.load(dest / "rollout.npz") as data:
        positions = data["positions"]
        ratio = volume_ratios(positions, tets)
        if not np.isfinite(ratio).all():
            raise FloatingPointError(f"Non-finite volume in {dest}")
        centers = np.stack([positions[:, ids].mean(axis=1, dtype=np.float64) for ids in sections], axis=1)
        return ratio, centers, positions


def tip_spread_mm(centers):
    """Largest 3D separation between two free-end centroids at each step."""
    tips = centers[:, :, -1]
    spread = np.zeros(tips.shape[1])
    for a, b in combinations(tips, 2):
        np.maximum(spread, np.linalg.norm(a - b, axis=1), out=spread)
    return 1000 * spread


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/beam-inversion", help="New output directory")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--video", action="store_true", help="Render all repeats to comparison.mp4 in the output directory")
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2 to measure tip spread")
    if args.output.exists():
        parser.error("Choose a new --output directory to preserve previous runs")
    if args.video:
        from examples.render_beam_inversion import render

    plan, config, scene = load_plan_and_scene(BEAM, resolve_device())
    tets = scene.tets.cpu().numpy()
    # Group vertices by rest cross-section, from the clamp at x=0 to the free tip.
    x = scene.rest[:, 0].cpu().numpy()
    sections = [np.flatnonzero(x == plane) for plane in np.unique(x)]
    plan["base_config"] = str((BEAM.parent / plan["base_config"]).resolve())
    # Observe every completed step, including transient inversions.
    plan["save_stride"] = 1
    args.output.mkdir(parents=True)
    rows = ["checkpoint  iters  runs inverted     min J   peak tip spread"]
    cases = {}
    for iterations in (config.solver.iterations, 5):
        cases[iterations] = {}
        plan["solver"]["iterations"] = iterations
        path = args.output / f"beam-{iterations}.yaml"
        path.write_text(yaml.safe_dump(plan))
        for date in ("2026-12-05", "2026-12-08"):
            tracks = []
            meshes = []
            minimum = np.inf
            inverted = 0
            for run in range(1, args.repeats + 1):
                dest = args.output / f"run{run}" / f"{date}-{iterations}"
                ratio, track, positions = measure(path, date, dest, tets, sections)
                # A negative signed volume ratio means a tet has turned inside out.
                flipped = ratio < 0
                steps = np.flatnonzero(flipped.any(axis=1))
                first = int(steps[0]) if len(steps) else None
                value = ratio.min()
                print(f"{dest.name} run {run}: min J = {value:.4f}, first inversion: {first}")
                tracks.append(track)
                if args.video:
                    meshes.append((positions, flipped))
                minimum = min(minimum, value)
                inverted += first is not None
            count = f"{inverted}/{args.repeats}"
            centers = np.stack(tracks)
            spread = tip_spread_mm(centers)
            rows.append(f"{date}  {iterations:5d}  {count:>13}  {minimum:8.4f}  {spread.max():13.2f} mm")
            if args.video:
                cases[iterations][date] = centers, spread, inverted, meshes
    summary = "\n".join(rows)
    (args.output / "summary.txt").write_text(summary + "\n")
    print(summary)
    if args.video:
        render(args.output / "comparison.mp4", cases, config.physics.dt, tets)


if __name__ == "__main__":
    main()
