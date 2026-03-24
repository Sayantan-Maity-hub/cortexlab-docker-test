#!/usr/bin/env python3
import time
import numpy as np
import uhd

# -----------------------------
# Basic RF parameters
# -----------------------------
CENTER_FREQ = 2.45e9       # 2.45 GHz
SAMPLE_RATE = 1e6          # 1 MS/s
TX_GAIN = 20               # adjust later if needed
TONE_FREQ = 100e3          # 100 kHz baseband tone
AMPLITUDE = 0.25           # keep below 1.0
ANTENNA = "TX/RX"
DURATION_SEC = 20

def main():
    print("[TX] Creating USRP...")
    usrp = uhd.usrp.MultiUSRP()

    print("[TX] Configuring USRP...")
    usrp.set_tx_rate(SAMPLE_RATE)
    usrp.set_tx_freq(uhd.libpyuhd.types.tune_request(CENTER_FREQ), 0)
    usrp.set_tx_gain(TX_GAIN, 0)
    usrp.set_tx_antenna(ANTENNA, 0)

    actual_rate = usrp.get_tx_rate()
    actual_freq = usrp.get_tx_freq()
    actual_gain = usrp.get_tx_gain()
    print(f"[TX] rate={actual_rate}, freq={actual_freq}, gain={actual_gain}")

    # Build one buffer of complex tone samples
    n = 16384
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    iq = (AMPLITUDE * np.exp(1j * 2 * np.pi * TONE_FREQ * t)).astype(np.complex64)

    st_args = uhd.usrp.StreamArgs("fc32", "sc16")
    tx_streamer = usrp.get_tx_stream(st_args)

    md = uhd.types.TXMetadata()
    md.start_of_burst = True
    md.end_of_burst = False
    md.has_time_spec = False

    print("[TX] Starting transmission...")
    t0 = time.time()
    first = True

    while time.time() - t0 < DURATION_SEC:
        if first:
            tx_streamer.send(iq, md)
            first = False
            md.start_of_burst = False
        else:
            tx_streamer.send(iq, md)

    # End burst
    md.end_of_burst = True
    tx_streamer.send(np.zeros(1, dtype=np.complex64), md)

    print("[TX] Transmission finished.")

if __name__ == "__main__":
    main()