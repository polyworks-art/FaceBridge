# FaceBridge Release Notes

## FaceBridge Windows Build

> **Prototype notice:** FaceBridge is an experimental prototype, not a polished
> production mocap product. Expect rough edges, tracking artifacts, and rig
> tuning work. It is intended for testing, research, prototyping, and feedback.

FaceBridge is a webcam-based facial mocap bridge for Blender Faceit. It tracks
facial expressions with MediaPipe, converts them into ARKit-style blendshape
values, cleans up unstable signals, and streams them to Faceit through the
iFacialMocap live receiver.

## What's Included

- Windows desktop app build.
- Live webcam face tracking.
- ARKit-style 52 blendshape output.
- iFacialMocap-compatible UDP streaming for Blender Faceit.
- Guided expression calibration.
- Live smoothing and expression strength controls.
- Sanity filter for reducing spikes and impossible shape combinations.
- Shape-key override dialog for disabling unwanted channels.
- Landmark fallbacks for weak webcam signals such as blink and cheek puff.
- Blender shape-key audit tool with recommended per-shape output limits.

## How To Run

Use the full `dist/FaceBridge` folder, not only the `.exe`.

```text
dist/FaceBridge/FaceBridge.exe
```

The build includes the MediaPipe face landmarker model, default profile, and
Blender audit helper scripts.

## Blender Faceit Setup

In Blender Faceit:

1. Open **Faceit > Live Recorder**.
2. Set **App** to **iFacialMocap**.
3. Set **Address** to `0.0.0.0`.
4. Set **Port** to `49983`.
5. Start the receiver.

In FaceBridge:

1. Select your camera.
2. Click **Start Tracking**.
3. Run calibration.
4. Enable **Send to Faceit**.

## Notes

This is an experimental prototype. Webcam capture is less accurate than iPhone
TrueDepth/ARKit capture, but FaceBridge includes calibration, sanity filtering,
shape overrides, and rig-specific limits to make regular webcam capture more
usable for Faceit rigs.
