# 3D Voxel Editor

Build voxel models in mid-air with your bare hands. A webcam tracks both hands: pinch to place blocks, point to erase, make a fist to move the model, open both palms to spin it. No headset, gloves or controller.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
[![Watch the demo](https://img.shields.io/badge/demo-YouTube-red.svg)](https://youtu.be/h-s8MqVtG1Y)

<p align="center">
  <img src="docs/assets/real-hands.gif" width="640" alt="A hand on a webcam pinches the air and draws a column of purple blocks beside blue and green ones, forming the letter H">
</p>
<p align="center"><sub>A real recording of the app, cropped to the hand and color graded.</sub></p>

## Watch the demo

<p align="center">
  <a href="https://youtu.be/h-s8MqVtG1Y"><img src="docs/assets/demo-video.jpg" width="720" alt="Watch the 4-minute demo on YouTube"></a>
</p>
<p align="center"><a href="https://youtu.be/h-s8MqVtG1Y"><b>Watch the full demo on YouTube (4 min)</b></a></p>

## Gestures

| Build | Change color | Erase |
| :---: | :---: | :---: |
| <img src="docs/assets/build.gif" width="250" alt="Pinch, move and release to place a row of blocks"> | <img src="docs/assets/color.gif" width="250" alt="Each peace sign switches to the next color"> | <img src="docs/assets/erase.gif" width="250" alt="One hand pinches while the other points at a blue column; letting go deletes it"> |
| Pinch, move, let go | Peace sign | Pinch with one hand, point with the other |
| **Spin** | **Move** | **Scatter and rebuild** |
| <img src="docs/assets/spin.gif" width="250" alt="Two open palms turn a rocket made of blocks"> | <img src="docs/assets/move.gif" width="250" alt="A fist moves the rocket"> | <img src="docs/assets/scatter.gif" width="250" alt="Thumb down blows the blocks apart, thumb up brings them back"> |
| Both palms open | Fist | Thumb down, thumb up |

<sub>"Erase" is a real recording showing both hands. The others are animations made for this project: the hand follows recorded motion, with finger poses redrawn for clarity, and the lighting is richer than in the app.</sub>

Left and right mean what you see on screen, which works like a mirror:

| Gesture | Action |
| --- | --- |
| Right pinch (0.5 s), move, release | Build a line of blocks |
| Left pinch + right index point | Mark blocks; release the pinch to delete them all |
| Left fist (0.5 s) | Grab and move the whole model |
| Both palms open (1 s) | Spread your hands to spin, raise one to tilt |
| Both fists (1 s) | Reset position and rotation |
| Right peace sign | Next color |
| Right thumb down / up (0.8 s) | Scatter the blocks / bring them back |
| Left peace sign / open palm | Start disco colors / freeze them |
| Left thumb up alone (5 s) | Clear everything (long, so it can't fire by accident) |

The keyboard covers the rest: save and load, OBJ export, undo and redo, symmetry, and turning the webcam background on or off. Press `H` in the app for the list, or see [docs/gestures.md](docs/gestures.md).

## Why this exists

Most hand-tracking demos stop at drawing a skeleton over the video. This project goes one step further and uses the hands as the only input device for a small 3D editor, which raises problems a demo never hits: two hands making different gestures at once, gestures that look alike for a few frames, holds that must not fire by accident, and a cursor that has to stay steady enough to hit a one-unit grid cell.

The answer here is a priority-ordered gesture state machine with hold timers, exponential smoothing on fingertip and palm positions, and an engine that keeps edits cheap (sparse storage, whole-model transforms as a single matrix).

## How it works

```mermaid
flowchart LR
    A[Webcam frame<br/>OpenCV] --> B[MediaPipe Hands<br/>21 landmarks x 2]
    B --> C[hand_tracker.py<br/>fingers up, pinch,<br/>exponential smoothing]
    C --> D[gestures.py<br/>priority state machine<br/>+ hold timers]
    D --> E[main.py<br/>gesture to action]
    E --> F[voxel_engine.py<br/>sparse grid, undo,<br/>physics]
    F --> G[renderer.py<br/>instanced cubes,<br/>bloom]
    B -. mirrored frame .-> H[ui_renderer.py<br/>webcam, HUD, cursors]
    G --> I[Pygame window]
    H --> I
```

Each frame: OpenCV reads the camera, MediaPipe runs on the **unmirrored** frame (so fingertip positions line up with the mirrored view), and only then is the frame flipped for display. `hand_tracker.py` turns landmarks into finger states and smoothed fingertip positions, `gestures.py` decides what the hands mean, `main.py` applies it to the engine, and two renderers draw the scene and the overlay.

### Design decisions worth reading

- **Gesture priority instead of a classifier.** Gestures are checked in a fixed order (both fists, both palms, full reset, delete, grab, place, scatter/restore), and the first match wins. (Color and disco gestures are edge-triggered and checked separately.) Two-hand gestures sit above one-hand ones, so pinching while the other hand points is never mistaken for building. The whole table is in [docs/gestures.md](docs/gestures.md).
- **Hold timers with a visible loading ring.** Every gesture that edits or moves the model needs a short hold (0.5 to 5 s) and draws progress around the hand, so a hand passing through a fist or a pinch on its way to another pose doesn't fire anything.
- **Delete collects, then commits.** While the delete gesture is held, voxels under the pointing fingertip go into a set; nothing is removed until the other hand releases its pinch, which then deletes the whole batch. An earlier version fired an event per voxel and the 0.3 s action cooldown blocked the release event, leaving delete stuck on. The gesture recognizer now holds a direct reference to the engine to avoid that.
- **Sparse storage.** Voxels live in `Dict[Tuple[int,int,int], Voxel]`. Lookup, placement and deletion are O(1), and empty space costs nothing. The cap is 10,000 voxels (`config.py`).
- **Move and rotate the model with one matrix.** Grab and rotate change a single model matrix in the shader, not the voxel data. The grab offset moves in whole-cell steps and is committed to the voxels when the grab ends, so later edits still land on integer cells; rotation stays in the matrix.
- **Instanced rendering.** The renderer packs 10 floats per voxel (position, color, rotation, selected flag) into an instance buffer and draws all cubes with one instanced call, plus one more for their wireframe edges. The buffer is rebuilt in Python every frame, which is fine at this scale but is the first thing to optimize for bigger scenes. A bloom post-process (bright-pass extract, blur, combine) adds the glow.
- **Placement is 2D on purpose.** Hand x/y map onto the z = 0 plane, so every placed block lands on a predictable cell and the delete cursor matches what you see. You get a 3D view of the result by rotating it with both palms.

More detail: [docs/architecture.md](docs/architecture.md).

## Quick start

You need Python 3.11, a webcam, and a GPU driver with OpenGL 3.3.

```bash
git clone https://github.com/ParshvCrafts/3D_Voxel_Editor.git
cd 3D_Voxel_Editor
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Keep both hands in frame. Press `H` for the controls and `D` to see what the gesture recognizer thinks your hands are doing. Without a camera, the app starts anyway on a dark background (keyboard and saved scenes still work).

Run the unit tests (no camera needed; the bloom test uses an offscreen OpenGL context and skips itself if none is available):

```bash
python -m unittest discover -s tests
```

## Status

Developed on Windows 11 with Python 3.11.9 and an OpenGL 3.3 core context. Not tested on macOS or Linux.

- **Shown working in the demo video and recordings:** building, erasing, moving, two-hand rotation, resetting, colors, disco, scatter and rebuild, webcam background, save and load.
- **Covered by unit tests** ([tests/](tests/)): gestures (fast lines without gaps, building with the other hand in view, spin speed, grabbing, short tracking flickers), a line as one undo step, clear and reset history, grab snapping with undo and redo, save and load, disco color restore, rejection of malformed scene files, and a check that moving bright blocks leave no glow trail.
- **Also tested by hand:** OBJ export, undo and redo.
- **Less tested:** symmetry mode.

## Project layout

```text
main.py             app loop, keyboard, gesture -> action routing
hand_tracker.py     MediaPipe wrapper, finger states, smoothing
gestures.py         priority-ordered gesture state machine
voxel_engine.py     sparse voxel grid, transforms, physics, undo/redo, save/load/OBJ
renderer.py         ModernGL scene: instanced voxels, grid, wireframes, bloom
ui_renderer.py      webcam panel, HUD, cursors, particles
utils.py            velocity tracking, ray casting, math helpers
config.py           every tunable value (timers, thresholds, colors, camera)
shaders/            GLSL for voxels, grid, bloom, HUD, particles
tests/              gesture, voxel engine and bloom tests
docs/               gesture reference, architecture notes, README images
```

## License

[MIT](LICENSE) © Parshv Patel
