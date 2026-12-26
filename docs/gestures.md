# Gestures and controls

Left and right mean **what you see on screen**. The app shows a mirror view, so your right hand is on the right.

## Gestures

Checked in this order; the first match wins.

| # | Gesture | Hold | Action |
| --- | --- | --- | --- |
| 1 | Both fists | 1 s | Reset the model's position and rotation |
| 2 | Both palms open (4+ fingers each) | 1 s | Rotate. Spread your hands to spin, raise one to tilt, close a hand to stop |
| 3 | Left thumb up, right hand neutral | 5 s | Clear every block and reset the transform |
| 4 | Left pinch + right index pointing | 0.5 s | Mark every block the fingertip passes; release the pinch to delete them together |
| 5 | Left fist, right hand not pinching | 0.5 s | Grab the model and move it |
| 6 | Right pinch, left hand not pinching | 0.5 s | Build. Keep pinching and move to extend the line, release to place it |
| 7 | Right thumb down | 0.8 s | Scatter the blocks |
| 8 | Right thumb up | 0.8 s | Bring them back |

These three fire at once, with no hold:

| Gesture | Action |
| --- | --- |
| Right peace sign (make it fresh each time) | Next color |
| Left peace sign | Start disco colors; repeat to restore the original colors |
| Left open palm, during disco | Keep the current disco colors |

## Keyboard

| Key | Action | Key | Action |
| --- | --- | --- | --- |
| H | Show or hide the controls | Esc | Quit |
| S / L | Save / load `voxel_scene.json` | E | Export `voxel_export.obj` and `.mtl` |
| Ctrl+Z | Undo | Ctrl+Shift+Z | Redo |
| 1-8 | Pick a color | O | Next color |
| A | Webcam as background, on or off | W | Small webcam preview (when A is off) |
| C | Clear all blocks | R | Reset the camera |
| G | Gravity burst, again to restore | T | Restore scattered blocks |
| I | Disco colors | P | Background particles |
| M | Symmetry | Shift+X / Y / Z | Symmetry axis |
| D | Debug information on the webcam image | F9 | Clean view, hides the debug panel |

F1 to F5 change the mode label and cursor color. Gestures work the same in every mode.

## If a gesture does not fire

- Keep the whole hand in frame, palm toward the camera, with even light.
- Hold still until the ring around your hand fills.
- Press `D` to see which fingers the app thinks are up.
- For blocks, pinch with one hand only. A second pinch or a pointing finger means delete.

Hold times and thresholds are in `GestureConfig` in [config.py](../config.py).
