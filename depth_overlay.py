"""Depth-cue overlay prototype for video-based remote operation.

Runs a monocular depth model on each video frame and draws two operator cues:
  1. a proximity colour band (near = red, far = transparent) over the image
  2. a relative distance readout between two user-picked image points
     (e.g. loader bucket and truck edge)

Monocular depth is RELATIVE, not metric. Distances shown are a relative index
unless you calibrate with --scale (metres per depth unit at a known reference).

Usage:
  python depth_overlay.py input.mp4 out.mp4 --points 640,360 900,420
  python depth_overlay.py input.mp4 out.mp4 --mock      # test overlay without a model
"""
import argparse
import cv2
import numpy as np


def load_model():
    from transformers import pipeline  # pip install transformers torch pillow
    from PIL import Image
    pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")

    def infer(frame_bgr):
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        pred = pipe(img)["predicted_depth"].squeeze().cpu().numpy()  # larger = nearer
        pred = cv2.resize(pred, (frame_bgr.shape[1], frame_bgr.shape[0]))
        return pred
    return infer


def mock_infer(frame_bgr):
    """Fake depth: nearer towards the bottom of the image (ground-plane assumption)."""
    h, w = frame_bgr.shape[:2]
    return np.tile(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (1, w))


def normalise(depth):
    lo, hi = np.percentile(depth, 2), np.percentile(depth, 98)
    return np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)  # 1 = nearest


def draw_overlay(frame, nearness, near_threshold, points, scale, ema_state):
    out = frame.copy()
    # proximity band: tint pixels nearer than threshold, stronger when nearer
    mask = nearness > near_threshold
    strength = ((nearness - near_threshold) / (1 - near_threshold)).clip(0, 1)
    red = np.zeros_like(frame); red[..., 2] = 255
    alpha = (strength * 0.55 * mask)[..., None]
    out = (out * (1 - alpha) + red * alpha).astype(np.uint8)

    if points and len(points) == 2:
        (x1, y1), (x2, y2) = points
        d1, d2 = nearness[y1, x1], nearness[y2, x2]
        gap = abs(d1 - d2)
        ema_state[0] = gap if ema_state[0] is None else 0.8 * ema_state[0] + 0.2 * gap  # smooth flicker
        g = ema_state[0]
        colour = (0, 0, 255) if g < 0.05 else (0, 200, 255) if g < 0.15 else (0, 200, 0)
        for p in points:
            cv2.circle(out, p, 8, colour, 2, cv2.LINE_AA)
        cv2.line(out, points[0], points[1], colour, 2, cv2.LINE_AA)
        label = f"gap {g * scale:.2f} m" if scale else f"relative gap {g:.2f}"
        cv2.putText(out, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--points", nargs=2, help="two points x,y (e.g. bucket and truck edge)")
    ap.add_argument("--near", type=float, default=0.7, help="nearness threshold for the red band (0-1)")
    ap.add_argument("--scale", type=float, default=None, help="metres per relative depth unit (calibration)")
    ap.add_argument("--every", type=int, default=1, help="run depth every N frames (speed)")
    ap.add_argument("--mock", action="store_true", help="use fake depth to test the overlay")
    a = ap.parse_args()

    points = [tuple(map(int, p.split(","))) for p in a.points] if a.points else None
    infer = mock_infer if a.mock else load_model()
    cap = cv2.VideoCapture(a.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    nearness, ema, i = None, [None], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if nearness is None or i % a.every == 0:
            nearness = normalise(infer(frame))
        writer.write(draw_overlay(frame, nearness, a.near, points, a.scale, ema))
        i += 1
    cap.release(); writer.release()
    print(f"wrote {i} frames to {a.output}")


if __name__ == "__main__":
    main()
