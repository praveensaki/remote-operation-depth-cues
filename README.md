# Depth cues for video-based remote operation

Exploratory work for the RISE master's thesis *Improving depth perception in video-based remote operation for mining*.

**Live pilot:** https://praveensaki.github.io/remote-operation-depth-cues/

## 1. Interactive pilot (`index.html`)
A browser test bed (Three.js) where you steer a loader bucket over a haul truck through a single fixed remote camera, under three interfaces:

| Condition | What the operator sees |
|---|---|
| Plain video | Camera feed only |
| Proximity band | Truck edges turn amber, then red, as the bucket closes in; a drop line marks the bucket on the ground. No numbers (relative cue). |
| Guided gap | Metric readout of forward, sideways and height offsets to the dump point |

Design: one practice run, then 3 trials per condition; condition order rotated by Latin square; truck position randomised; no accuracy feedback after practice. Logged per trial: centre error (m), height above rim (m), time (s), collisions. Results are charted on the page and can be copied as CSV.

## 2. Depth overlay on real video (`depth_overlay.py`)
Runs the monocular depth model Depth Anything V2 Small on each video frame and draws a proximity colour band plus a smoothed gap indicator between two chosen points (for example bucket and truck edge).

```
pip install opencv-python numpy transformers torch pillow
python depth_overlay.py loader.mp4 out.mp4 --points 640,360 900,420 --every 3
python depth_overlay.py loader.mp4 out.mp4 --mock   # test the overlay without the model
```

## Limitations
- The pilot is a simulated scene with exact geometry; real monocular depth is relative, not metric, so a metric cue needs calibration.
- Keyboard is not a joystick; no latency, dust or vibration model.
- One person's runs are a demonstration of the measures, not evidence. A real study would add NASA-TLX workload, eye tracking and industry operators.
- `depth_overlay.py` has been tested in mock mode; results on real footage are still to be added.

Author: Praveen Saki · praveen.saki3@gmail.com
