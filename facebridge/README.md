# FaceBridge

**Webcam facial mocap → Blender Faceit, using a normal webcam.**

FaceBridge tracks your face through any standard webcam, estimates ARKit-style
facial blendshapes with MediaPipe, and streams them over UDP in an
**iFacialMocap-compatible** format. Blender's **Faceit** add-on can then receive
that stream through its iFacialMocap Live Recorder and drive your character's
face — no iPhone required.

```
Webcam → MediaPipe Face Landmarker → ARKit blendshapes → iFacialMocap UDP → Blender Faceit
```

---

## What FaceBridge does

- Opens a desktop window with a live webcam preview.
- Detects your face and estimates 52 ARKit-style blendshapes (mouth, eyes,
  brows, jaw, cheeks, etc.).
- Improves blink capture with an additional eye-landmark closure check, so
  webcam blinks are less dependent on MediaPipe's raw blink score.
- Adds a landmark-based fallback for weak webcam channels such as `cheekPuff`.
- Smooths the values to reduce jitter.
- Runs a live sanity filter before sending to Faceit, reducing impossible shape
  combinations and one-frame spikes that would overdrive the rig.
- Lets you calibrate a neutral/resting pose.
- Streams the values over UDP to Faceit's iFacialMocap receiver.

---

## 1. Install dependencies

Requires **Python 3.11 or 3.12** (MediaPipe wheels can lag on the newest
Python). From the `facebridge/` folder:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows PowerShell/CMD
pip install -r requirements.txt
```

## 2. Download the MediaPipe model

FaceBridge needs the **Face Landmarker** model (which includes blendshape
output). It is not bundled in this repo.

Download:

```
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

Place it here:

```
facebridge/models/face_landmarker.task
```

If the file is missing, FaceBridge will show a clear message telling you where
to put it.

## 3. Run the app

```bash
cd facebridge
python app.py
```

1. Pick your **Camera** from the dropdown (click **Refresh** if needed).
2. Click **Start Tracking** — you should see the webcam preview and
   **Face: Yes**.
3. Run the **Expression Calibration** wizard (see below) for best quality.
4. Tick **Send to Faceit** to start streaming.

The **Face Rig Preview** stays front-facing while expressions update live. The
mesh overlay on the video still follows your face so tracking accuracy is easy
to check.

---

## Expression Calibration (recommended)

Webcam tracking is much more stable and expressive when calibrated to *your*
face. Click **Run Calibration** (tracking must be running) to open a short
guided wizard. It records ~2 seconds for each of these poses:

> Neutral Face · Open Mouth · Smile · Frown · Raise Brows · Blink Left ·
> Blink Right · Squint · Puff Cheeks · Pucker / Kiss Mouth

From those samples it learns each shape's **neutral** (median of the relaxed
face) and **max** (peak of the expression), then remaps live values into a clean
0–1 range with deadzones, gamma curves, decisive blinks, and conflict fixes
(e.g. open mouth suppresses "mouth close", a smile suppresses the opposing
frown). Smile-related outputs are capped and competing mouth shapes are damped
so stylised Faceit rigs do not overdrive into extreme mouth corners. The result
is saved to:

```
profiles/default_profile.json
```

Profile buttons: **Run Calibration**, **Save**, **Load**, **Reset** (back to
safe defaults). The file is plain JSON — you can hand-tune `gain`, `deadzone`,
`smoothing`, `attack`, `release`, and `curve_gamma` per shape. The **Smoothing**
and **Expression** sliders adjust global smoothing and strength live. The
**Sanity filter** checkbox enables a live plausibility pass before values are
sent to Faceit. The
**Shape Overrides** dialog can force individual shape keys to `0`, which is
useful for disabling unstable or unwanted rig controls.

### Blender shape-key audit

For rig-specific safety limits, run
`tools/blender_shape_key_audit.py` inside Blender with the Faceit mesh selected.
It visits every shape key, screenshots it, measures how extreme the deformation
is compared with Basis, and writes:

```
facebridge_shape_audit/audit_report.json
facebridge_shape_audit/facebridge_profile_limits.json
```

Merge the generated limits into the FaceBridge profile:

```bash
python tools/merge_shape_limits.py path\to\facebridge_profile_limits.json
```

FaceBridge also has a **Run Blender Shape Audit** button. It checks whether
Blender is running, reads the open `.blend` path from the Blender process, and
starts a second Blender instance with the audit script. Save and open the
`.blend` file in Blender first; unsaved scenes cannot be launched this way. When
the audit finishes, FaceBridge shows a results popup listing the recommended
per-shape limits.

---

## 4. Set up Blender Faceit

In Blender, with the Faceit add-on installed:

1. Go to **Faceit > Live Recorder**.
2. Set **App** to **iFacialMocap**.
3. Set **Address** to **0.0.0.0**.
4. Set **Port** to **49983**.
5. Click **Start Receiver**.

In FaceBridge, make sure:

- **Target IP** = `127.0.0.1` (same machine as Blender)
- **Target Port** = `49983`
- **Send to Faceit** is ticked

> Running Blender on a **different** PC? Set FaceBridge's **Target IP** to that
> PC's LAN IP address (e.g. `192.168.1.50`) instead of `127.0.0.1`.

---

## Troubleshooting

**Faceit receives nothing / no connection**
- Confirm **Send to Faceit** is ticked in FaceBridge.
- Confirm the port matches on both sides (default **49983**).
- Confirm the IP is correct: `127.0.0.1` for the same machine, or the
  Blender PC's LAN IP for a second machine.
- Start the Faceit receiver **before** streaming, then re-tick Send to Faceit.

**Firewall**
- Windows Firewall may block UDP. Allow Python (or `python.exe`) through the
  firewall for **Private** networks, or temporarily allow the app when prompted.
- For same-machine streaming (`127.0.0.1`) the firewall usually isn't involved,
  but security software can still interfere.

**Wrong port**
- Faceit's iFacialMocap default is **49983**. If you change it in Faceit, set
  the same value in FaceBridge's **Target Port** field, then re-tick Send.

**Camera not found**
- Click **Refresh**. Close other apps that may be using the webcam (Zoom,
  Teams, OBS, browser tabs).
- If the dropdown shows "No camera found", check Windows camera privacy
  settings (Settings > Privacy & security > Camera).

**No face detected**
- Improve lighting and face the camera directly.
- Make sure the model file is the correct **Face Landmarker** model with
  blendshapes (see step 2).

**Tracking jitter**
- Increase smoothing: in `utils/smoothing.py`, raise
  `DEFAULT_SMOOTHING_FACTOR` (e.g. `0.6`–`0.8`). Higher = smoother but laggier.
- Recalibrate your neutral pose.

---

## MVP limitations (read this)

FaceBridge is a **first prototype**. Specifically:

- **Head rotation is a placeholder.** Head/eye pose is currently sent as a
  fixed neutral value. Only the blendshape (expression) data is real. Real head
  pose from the MediaPipe transform matrix is a planned improvement.
- **The iFacialMocap payload format may need tuning.** The wire format is not
  officially documented and is based on the community/reverse-engineered format.
  If Faceit connects but values look wrong, edit the single function
  `build_ifacialmocap_payload` in
  [streaming/ifacialmocap_sender.py](streaming/ifacialmocap_sender.py) — that is
  the only place the format lives.
- `tongueOut` is always `0` because MediaPipe does not estimate it.

**The first goal is simply to verify that Blender Faceit receives expression
data from a webcam.** Everything else (accuracy, head pose, packaging) comes
after that works.

---

## Project structure

```
facebridge/
  app.py                       # entry point
  requirements.txt
  README.md
  models/                      # put face_landmarker.task here
  profiles/                    # calibration profiles (default_profile.json)
  tracker/
    mediapipe_tracker.py       # MediaPipe Face Landmarker + head pose
  streaming/
    ifacialmocap_sender.py     # UDP sender + iFacialMocap payload builder
  ui/
    main_window.py             # PySide6 window + capture loop
    calibration_wizard.py      # guided Expression Calibration dialog
    face_wireframe.py          # live face-mesh preview / video overlay
  utils/
    calibration_mapper.py      # profile load/save + per-shape value remapping
    smoothing.py               # One Euro / exponential smoothing
    arkit_names.py             # 52 ARKit blendshape names
  tools/
    udp_listen.py              # diagnostic UDP listener
    test_sweep.py              # send a test jaw sweep to Faceit
```

> Packaging note: the code keeps imports and paths PyInstaller-friendly, but the
> installer/build step is intentionally **not** set up yet.
