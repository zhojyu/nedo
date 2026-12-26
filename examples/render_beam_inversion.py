"""Optional side-by-side replay for examples.beam_inversion."""

import subprocess
from functools import cache
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def wireframe(draw, points, edges, faces, flipped_tets, color):
    """Draw all tetrahedral edges, emphasizing the front surface and inverted cells."""
    xy = 2 * points
    for a, b in edges:
        draw.line((*xy[a], *xy[b]), fill="#334c60", width=2)
    # Front faces have negative projected area because screen y points down.
    triangles = xy[faces]
    u, v = (triangles[:, 1:] - triangles[:, :1]).transpose(1, 0, 2)
    for tri in triangles[u[:, 0] * v[:, 1] < u[:, 1] * v[:, 0]]:
        draw.polygon([tuple(p) for p in tri], outline=color, width=4)
    for tet in flipped_tets:
        for a, b in combinations(tet, 2):
            draw.line((*xy[a], *xy[b]), fill="#ff4049", width=7)


def render(output, cases, dt, tets):
    background, rule, white, pale = "#091522", "#304150", "#f6f9fd", "#aec1d4"
    colors = ("#59daff", "#ffae54")
    fps = 30
    samples = [case for pair in cases.values() for case in pair.values()]
    repeats, steps = samples[0][0].shape[:2]

    # Keep the same run index for both checkpoints and iteration budgets.
    def peak_count(run):
        return max(meshes[run][1].sum(axis=1).max() for _, _, _, meshes in samples)

    run = max(range(repeats), key=peak_count)
    print(f"Wireframe: run {run + 1}/{repeats}, peak inverted tetrahedra: {peak_count(run)}")
    edges = np.concatenate([tets[:, pair] for pair in combinations(range(4), 2)])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    triangles = tets[:, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]].reshape(-1, 3)
    _, ids, count = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True, return_counts=True)
    faces = triangles[ids[count == 1]]

    # Fit a single oblique view to all panels. No per-frame recentering.
    eye = np.array([0.35, 0.36, 1.0])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 1, 0], eye)
    right /= np.linalg.norm(right)
    camera = np.stack([right, np.cross(right, eye)], axis=1)
    views = [meshes[run][0] @ camera for _, _, _, meshes in samples]
    views += [centers @ camera for centers, _, _, _ in samples]
    low = np.min([v.reshape(-1, 2).min(axis=0) for v in views], axis=0)
    high = np.max([v.reshape(-1, 2).max(axis=0) for v in views], axis=0)
    scale = min(np.array([552, 550]) / np.maximum(high - low, 1e-9))
    mid = (low + high) / 2

    @cache
    def font(size, bold):
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", 2 * size)

    def frame(iterations, step, caption):
        image = Image.new("RGB", (3840, 2160), background)
        draw = ImageDraw.Draw(image)

        def text(x, y, msg, size, color=white, bold=False, anchor="lm"):
            draw.text((2 * x, 2 * y), msg, fill=color, font=font(size, bold), anchor=anchor)

        def line(x, y, u, v, color=rule, width=2):
            draw.line((2 * x, 2 * y, 2 * u, 2 * v), fill=color, width=2 * width)

        text(62, 64, f"NeDO   /   Beam with {len(tets)} tetrahedra", 46, bold=True)
        text(1858, 64, f"{iterations} iterations per step    /    {step * dt:.3f} s", 31, pale, anchor="rm")
        line(62, 122, 1858, 122)
        line(960, 154, 960, 906)
        for side, (date, (centers, spread, _, meshes)) in enumerate(cases[iterations].items()):
            left, color = 64 + side * 926, colors[side]
            positions, flipped = meshes[run]
            bad = tets[flipped[step]]
            text(left, 184, date, 41, color, True)
            text(left + 846, 184, f"{len(bad)} inverted now", 32, "#ff7169" if len(bad) else white, True, "rm")
            points = (positions[step] @ camera - mid) * scale + [left + 279, 578]
            x, y = (centers[run, step, 0] @ camera - mid) * scale + [left + 261, 578]
            line(x, y - 43, x, y + 43, pale, 5)
            for k in range(-4, 4):
                line(x - 12, y + 10 * k + 12, x, y + 10 * k, pale)
            wireframe(draw, points, edges, faces, bad, color)
            cx = left + 715
            text(cx, 342, f"All {repeats} runs", 29, pale, anchor="mm")
            paths = (centers[:, step] @ camera - mid) * (scale * 0.45) + [cx, 526]
            for path in paths:
                draw.line([tuple(p) for p in 2 * path], fill=color, width=3, joint="curve")
            for x, y in 2 * paths[:, -1]:
                draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=color, outline=background, width=2)
            text(cx, 715, f"{spread[step]:.1f} mm", 39, white, True, "mm")
            text(cx, 763, "tip spread", 27, pale, anchor="mm")
        line(62, 942, 1858, 942)
        text(62, 985, caption, 34, bold=True)
        text(62, 1040, f"Mesh: run {run + 1}/{repeats}, selected for peak inversions. Insets: one line per run.", 24, pale)
        text(1858, 1040, f"NeDO   /   {fps * dt:g}x speed + pauses", 24, pale, anchor="rm")
        return image.resize((1920, 1080), Image.Resampling.LANCZOS).tobytes()

    def shots():
        for iterations, pair in cases.items():
            peak = int(np.maximum.reduce([spread for _, spread, _, _ in pair.values()]).argmax())
            flips = np.maximum.reduce([meshes[run][1].sum(axis=1) for _, _, _, meshes in pair.values()])
            for step in range(steps):
                if step == steps - 1:
                    counts = "     /     ".join(f"{date}: {n}/{repeats}" for date, (_, _, n, _) in pair.items())
                    yield step, iterations, f"Runs with an inverted tetrahedron:    {counts}", 3 * fps
                elif flips[step] and step == flips.argmax():
                    yield step, iterations, "Red edges mark tetrahedra that have turned inside out.", 3 * fps
                elif step == peak:
                    yield step, iterations, "Largest tip spread for this iteration budget.", 2 * fps
                else:
                    caption = "Same beam, same starting conditions. Red edges mark inverted tetrahedra."
                    yield step, iterations, caption, fps if step == 0 else 1

    command = [
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080",
        "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for step, iterations, caption, count in shots():
            data = frame(iterations, step, caption)
            for _ in range(count):
                proc.stdin.write(data)
    if proc.returncode:
        raise RuntimeError("FFmpeg encoding failed")
    print(f"Saved {output}")
