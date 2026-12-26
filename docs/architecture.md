# Architecture

## One frame

1. OpenCV reads the webcam. MediaPipe Hands runs on the raw frame, which is then flipped into a mirror view.
2. `hand_tracker.py` turns 21 landmarks per hand into finger states, a pinch flag and smoothed world positions.
3. `gestures.py` runs the state machine and returns one event or nothing.
4. `main.py` applies the event to `voxel_engine.py`.
5. `renderer.py` draws the blocks and bloom; `ui_renderer.py` draws the webcam image, cursors, rings and help.

## Left and right

MediaPipe names hands as if the input image were already mirrored. The app gives it the raw frame, so the hand
MediaPipe calls "Left" is the one people see on the **right** of the screen. The code uses MediaPipe's names.
The docs and the in-app help use what people see.

## Coordinates

| Space | Range | Used for |
| --- | --- | --- |
| MediaPipe | 0 to 1 | Raw landmarks |
| World | about -9 to 9 in x, -6 to 6 in y | 3D scene |
| Grid | integers | Keys of the voxel dictionary |

```python
world_x = (0.5 - x) * 18.0
world_y = (0.5 - y) * 12.0
world_z = 0.0
```

Hands always build on the z = 0 layer. That keeps the cursor, the preview and the block in the same place.

## Gesture state machine

Every gesture goes from idle, to charging while the ring fills, to active, and back to idle. Two-hand gestures are
checked before one-hand gestures. The full order is in [gestures.md](gestures.md).

After a finished action the recognizer pauses for 0.3 s (`ACTION_COOLDOWN`), and nothing can change state in that
time. Build, grab and rotate send an event on every frame while they are held; those don't start the pause
(`_is_continuous`), so the hand is read on every frame. Build also fills every cell between two frames. Delete
collects blocks in a set and returns a single event when the pinch is released.

## Voxel engine

- Blocks are stored in `Dict[Tuple[int, int, int], Voxel]`, up to `MAX_VOXELS` (10,000 by default).
- Moving and rotating the model changes one matrix, sent to the shader as `u_model`. A move is written back to the
  blocks when the grab ends. Rotation stays in the matrix.
- Scatter and restore are physics states on the engine: normal, scattered, restoring, normal.
- Undo and redo cover placing, deleting, moving and clearing.

## Rendering

Order: webcam background, blocks, edges, preview cube, bloom, interface.

- All blocks are drawn in one instanced call. Each instance has 10 floats: position, color, rotation, selected.
- Bloom passes must run with blending off. With it on, dark pixels never clear and moving blocks leave a glow
  trail. `tests/test_bloom.py` guards this.
- `bloom_combine.frag` keeps the scene's alpha so the webcam shows through. The grid is skipped over the webcam.
