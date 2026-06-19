# FaceBridge Roadmap

This roadmap lists possible future upgrades for bringing FaceBridge closer to
iPhone/ARKit-style tracking quality. These items are not part of the current
release; they are directions for future development.

## Core Product Principle

FaceBridge should stay **webcam-first**. The main reason for the project is that
users can start with hardware they already have at home: a normal webcam and a
PC. Optional depth cameras, RTX acceleration, or external SDKs can improve
quality later, but they should not become baseline requirements.

## Tracking Quality

- **Better tracking backends:** Evaluate stronger face tracking systems beyond
  MediaPipe, including NVIDIA/RTX-oriented SDKs or neural face tracking models
  that can estimate expressions more robustly from webcam footage.
- **NVIDIA integration research:** NVIDIA Broadcast itself is probably not a
  true tracking backend because it mainly exposes an enhanced virtual camera,
  not ARKit-style landmarks or blendshape values. It could still be used as a
  camera input, but the higher-value path is researching NVIDIA Maxine/AR SDK
  availability or a TensorRT-powered custom blendshape model.
- **Tracking backend interface:** Refactor FaceBridge around a backend contract
  such as `process(frame) -> TrackResult`, so MediaPipe, NVIDIA/Maxine,
  TensorRT, or future models can be swapped without rewriting the UI, sender,
  calibration, or filtering pipeline.
- **TensorRT acceleration:** Investigate exporting or training a webcam-to-ARKit
  model and running it through NVIDIA TensorRT for lower-latency GPU inference
  on RTX hardware.
- **Audio2Face as an optional layer:** Evaluate NVIDIA Audio2Face only as a
  speech/lip-sync enhancement or offline cleanup assist. It is not a direct
  replacement for webcam expression tracking.
- **Depth-aware capture:** Add optional support for depth cameras or stereo
  webcams to recover information that a normal 2D webcam cannot provide.
- **More landmark-based estimators:** Add custom geometry estimators for weak
  channels such as `mouthPucker`, `mouthPress`, `mouthStretch`, `cheekSquint`,
  `eyeWide`, and asymmetric jaw/mouth movement.
- **Eye and gaze improvements:** Add better iris/gaze stabilization and separate
  blink, squint, wide-eye, and look-direction signals more reliably.

## Animation Cleanup

- **Recorded-take cleanup:** Save raw tracking takes, run an offline cleanup
  pass with lookahead smoothing, spike removal, blink reconstruction, and curve
  simplification, then replay the cleaned animation to Faceit.
- **AI correction layer:** Train or fine-tune a model that takes MediaPipe
  landmarks/blendshapes and predicts cleaner ARKit-style values from curated
  reference data.
- **Export pipeline:** Add export/replay formats so cleaned animation can be
  baked or re-streamed instead of only sent live.

## Calibration And Retargeting

- **Per-user calibration upgrade:** Capture multiple samples per expression,
  reject bad samples automatically, and learn better neutral/min/max ranges for
  each performer.
- **Rig-specific retargeting profiles:** Create character-specific caps, gains,
  deadzones, and conflict rules so stylized rigs do not overreact to generic
  ARKit values.
- **Automatic rig analysis:** Improve the Blender shape-key audit with visual
  checks, penetration detection, and stronger recommended limits.

## Reliability

- **Quality monitor:** Detect bad lighting, motion blur, extreme head angles,
  partial occlusion, low FPS, or poor camera framing before values are sent to
  Faceit.
- **Better diagnostics:** Add graphs for raw values, filtered values, dropped
  frames, UDP status, and per-shape confidence.
- **Packaging improvements:** Reduce bundle size, add an installer, and make
  model/profile paths easier to manage across updates.
