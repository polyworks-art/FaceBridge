"""Diagnostic UDP listener / handshake sniffer for FaceBridge.

Two jobs:

1) Confirm FaceBridge's packets arrive and are well-formed (the obvious case).
2) Detect whether FACEIT itself sends anything to port 49983 (a "handshake" /
   poll). Some iFacialMocap receivers don't accept an unsolicited push: they
   first send a request packet to the device and only then expect the stream.

HOW TO USE for the handshake test:
    1. In FaceBridge, turn OFF "Send to Faceit" (so the only packets we see
       come from Faceit, not from us).
    2. Run this script:   python tools/udp_listen.py
    3. In Faceit set Address = 127.0.0.1, Port = 49983, click Start Receiver.
    4. Watch the output:
         * If you see a packet FROM Blender/Faceit (often containing
           "iFacialMocap_..." or some token) -> Faceit uses a HANDSHAKE and we
           must reply to it. Tell Claude what the packet says.
         * If you see NOTHING from Faceit -> Faceit is a passive listener and
           the problem is elsewhere (parser / character registration).

NOTE: only one program can bind the port at a time. Run this with Faceit's
receiver stopped first; this tool grabs the port, then start Faceit so its
handshake (a send) still reaches us.
"""

import socket

PORT = 49983


def looks_like_facebridge(text: str) -> bool:
    # Our stream always contains these ARKit/iFM tokens.
    return "jawOpen" in text or "browInnerUp" in text


def main() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", PORT))
    print(f"Listening on 0.0.0.0:{PORT} ... (Ctrl+C to stop)\n")
    print("Waiting for packets. Looking especially for NON-FaceBridge senders")
    print("(those would be a Faceit handshake).\n")

    fb_count = 0
    while True:
        data, addr = sock.recvfrom(8192)
        text = data.decode("utf-8", errors="replace")

        if looks_like_facebridge(text):
            fb_count += 1
            if fb_count % 30 == 1:
                print(f"[FaceBridge stream] {fb_count} pkts, last from "
                      f"{addr[0]}:{addr[1]} ({len(data)} bytes)")
        else:
            # This is the interesting one: something that is NOT our stream.
            print("\n*** NON-FaceBridge packet (possible Faceit handshake) ***")
            print(f"    from {addr[0]}:{addr[1]}  ({len(data)} bytes)")
            print(f"    raw: {text!r}")
            print("    -> Tell Claude exactly what this says.\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
