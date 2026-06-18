"""Decisive path test: stream a jawOpen sweep straight to 127.0.0.1:49983.

This bypasses the FaceBridge UI entirely and sends a known, strong signal
(jaw opening and closing) using the exact same payload builder. Watch the
Faceit character's jaw:

  * Jaw moves  -> the whole path (UDP -> Faceit -> baked shapes) works; the
                  only issue was FaceBridge's target IP / send toggle.
  * No movement -> the problem is inside Faceit (character not the active
                  mocap target, wrong shape mapping, receiver not really on).

Run:  python tools/test_sweep.py
(Stop with Ctrl+C. Best to turn OFF "Send to Faceit" in the app first so the
signals don't mix.)
"""

import math
import os
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from streaming.ifacialmocap_sender import build_ifacialmocap_payload
from utils.arkit_names import empty_blendshape_dict

HOST = "127.0.0.1"
PORT = 49983


def main() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f"Sweeping jawOpen 0->100 to {HOST}:{PORT} at ~30 fps. Ctrl+C to stop.")
    t = 0.0
    while True:
        # 0..100 sine sweep, ~1.5s per cycle.
        val = (math.sin(t) * 0.5 + 0.5) * 100.0
        shapes = empty_blendshape_dict()
        shapes["jawOpen"] = val
        shapes["mouthSmileLeft"] = val   # a second obvious one
        shapes["mouthSmileRight"] = val
        payload = build_ifacialmocap_payload(shapes)
        sock.sendto(payload.encode("utf-8"), (HOST, PORT))
        t += 0.25
        time.sleep(1.0 / 30.0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
