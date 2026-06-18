# FaceBridge

**Webcam facial motion capture for Blender Faceit.**

FaceBridge turns a regular webcam into an ARKit-style facial mocap source. It
tracks your face with MediaPipe, converts the result into 52 ARKit-compatible
blendshape values, cleans up unstable signals, and streams them to Blender
Faceit through the iFacialMocap live receiver.

No iPhone is required.

## Why It Exists

High-quality facial mocap is usually tied to an iPhone, dedicated depth sensors,
or paid capture tools. FaceBridge is a lightweight desktop bridge for artists,
technical animators, indie developers, and Blender users who want to test facial
performance capture with hardware they already have.

It is not a full replacement for TrueDepth/ARKit capture, but it gives you a
practical webcam-based pipeline that can drive Faceit rigs live and be tuned per
character.

## Who It Helps

- Blender artists using Faceit who do not have an iPhone.
- Indie teams prototyping facial animation quickly.
- Rigging and technical-art workflows that need ARKit blendshape input.
- Creators who want live expression preview, calibration, and safety limits for
  stylized characters.
- Developers experimenting with webcam-to-blendshape pipelines.

## What Makes It Useful

- **Webcam input:** Uses a normal camera instead of phone hardware.
- **ARKit-style output:** Produces the 52 blendshape channels expected by
  iFacialMocap/Faceit workflows.
- **Live Faceit streaming:** Sends UDP packets to Blender Faceit's
  iFacialMocap receiver.
- **Expression calibration:** Records neutral and key expressions to remap raw
  MediaPipe values into more usable rig controls.
- **Landmark fallbacks:** Adds custom geometry-based helpers for weak webcam
  channels such as blink and cheek puff.
- **Sanity filtering:** Reduces impossible combinations, spikes, and values that
  would overdrive a rig.
- **Shape overrides:** Disable unstable or unwanted shape keys by forcing them
  to zero.
- **Rig safety audit:** Can launch a Blender shape-key audit that tests each
  shape key, screenshots it, and recommends per-shape output limits.
- **Front-facing rig preview:** Shows a live wireframe preview of expressions
  while avoiding head-rotation drift in the side preview.

## How It Works

```text
Webcam
  -> MediaPipe Face Landmarker
  -> ARKit-style blendshape values
  -> calibration / fallbacks / sanity filter / rig limits
  -> iFacialMocap-compatible UDP stream
  -> Blender Faceit
```

FaceBridge keeps the network protocol isolated in one sender module, so the
tracking, calibration, filtering, and Faceit transport can be tuned separately.

## Current Capabilities

- Live webcam preview with optional mesh overlay.
- Face-mesh rig preview and active-shape readout.
- Camera selection and target IP/port configuration.
- Guided expression calibration wizard.
- Per-shape profile settings stored as JSON.
- Live smoothing and expression-strength controls.
- Optional sanity filter before streaming.
- Shape-key override dialog.
- Blender shape-key audit launcher.
- Profile limit merging from Blender audit results.

## Requirements

- Windows recommended for the current desktop workflow.
- Python 3.11 or 3.12.
- A webcam.
- Blender with the Faceit add-on.
- MediaPipe Face Landmarker model:
  `face_landmarker.task`

Python dependencies are listed in:

```text
facebridge/requirements.txt
```

## Setup

From the repository root:

```bash
cd facebridge
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Download the MediaPipe Face Landmarker model and place it here:

```text
facebridge/models/face_landmarker.task
```

The expected model is the MediaPipe Face Landmarker task file with blendshape
support.

## Run FaceBridge

```bash
cd facebridge
python app.py
```

Basic workflow:

1. Choose your camera.
2. Click **Start Tracking**.
3. Run **Expression Calibration**.
4. In Blender Faceit, start the iFacialMocap receiver.
5. Enable **Send to Faceit** in FaceBridge.

## Blender Faceit Setup

In Blender:

1. Open **Faceit > Live Recorder**.
2. Set **App** to **iFacialMocap**.
3. Set **Address** to `0.0.0.0`.
4. Set **Port** to `49983`.
5. Start the receiver.

In FaceBridge:

- Use `127.0.0.1` if Blender runs on the same machine.
- Use the LAN IP of the Blender machine if streaming to another PC.
- Keep the port matched with Faceit.

## Blender Shape-Key Audit

FaceBridge includes tooling to inspect how extreme a character's shape keys are.
The audit opens the current `.blend` in a second Blender instance, activates each
shape key, screenshots it, measures deformation against Basis, and writes
recommended FaceBridge output limits.

Use the **Run Blender Shape Audit** button in FaceBridge, or run the script
inside Blender:

```text
facebridge/tools/blender_shape_key_audit.py
```

Generated output:

```text
facebridge_shape_audit/audit_report.json
facebridge_shape_audit/facebridge_profile_limits.json
facebridge_shape_audit/audit_done.json
```

FaceBridge shows a result popup when the audit completes and can apply the
recommended limits to the current profile.

## Project Status

FaceBridge is an experimental prototype. It already drives Faceit with live
webcam data, but webcam facial capture is inherently less stable than iPhone
TrueDepth/ARKit capture.

The main quality work now is:

- improving weak blendshape estimators,
- adding more landmark-based fallbacks,
- refining rig-specific output limits,
- improving recorded-take cleanup,
- and tuning retargeting profiles per character.

## Known Limitations

- Webcam tracking does not provide true depth like an iPhone TrueDepth camera.
- Some subtle shapes need custom fallback logic.
- `tongueOut` is not estimated by MediaPipe.
- Head rotation is intentionally not streamed by default.
- The iFacialMocap wire format is community/reverse-engineered and may need
  tuning for specific Faceit versions.
- The Blender audit uses geometric heuristics, not visual AI judgment.

## Repository Layout

```text
facebridge/
  app.py
  requirements.txt
  models/
  profiles/
  tracker/
  streaming/
  ui/
  utils/
  tools/
```

## License

MIT License. See [LICENSE](LICENSE).
