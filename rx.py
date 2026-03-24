#!/usr/bin/env python3
import json
import numpy as np
import uhd

CENTER_FREQ = 2.45e9
SAMPLE_RATE = 1e6
RX_GAIN = 20
ANTENNA = "TX/RX"
NUM_SAMPS = 200000

def main():
    print("[RX] Creating USRP...")
    usrp = uhd.usrp.MultiUSRP()

    print("[RX] Configuring USRP...")
    usrp.set_rx_rate(SAMPLE_RATE)
    usrp.set_rx_freq(uhd.libpyuhd.types.tune_request(CENTER_FREQ), 0)
    usrp.set_rx_gain(RX_GAIN, 0)
    usrp.set_rx_antenna(ANTENNA, 0)

    actual_rate = usrp.get_rx_rate()
    actual_freq = usrp.get_rx_freq()
    actual_gain = usrp.get_rx_gain()
    print(f"[RX] rate={actual_rate}, freq={actual_freq}, gain={actual_gain}")

    st_args = uhd.usrp.StreamArgs("fc32", "sc16")
    rx_streamer = usrp.get_rx_stream(st_args)

    max_samps = rx_streamer.get_max_num_samps()
    recv_buffer = np.zeros((1, max_samps), dtype=np.complex64)
    collected = []

    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = True
    rx_streamer.issue_stream_cmd(cmd)

    md = uhd.types.RXMetadata()

    print("[RX] Receiving samples...")
    total = 0
    while total < NUM_SAMPS:
        num_rx = rx_streamer.recv(recv_buffer, md, timeout=3.0)
        if md.error_code != uhd.types.RXMetadataErrorCode.none:
            print(f"[RX] Metadata error: {md.strerror()}")
            break
        if num_rx > 0:
            chunk = recv_buffer[0, :num_rx].copy()
            collected.append(chunk)
            total += num_rx

    stop_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
    rx_streamer.issue_stream_cmd(stop_cmd)

    if not collected:
        raise RuntimeError("No samples received.")

    samples = np.concatenate(collected)
    samples = samples[:NUM_SAMPS]

    power_linear = float(np.mean(np.abs(samples) ** 2))
    power_db = 10 * np.log10(power_linear + 1e-12)

    # FFT peak estimate
    nfft = min(65536, len(samples))
    win = np.hanning(nfft).astype(np.float32)
    spec = np.fft.fftshift(np.fft.fft(samples[:nfft] * win))
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / SAMPLE_RATE))
    peak_idx = int(np.argmax(np.abs(spec)))
    peak_freq_offset_hz = float(freqs[peak_idx])

    result = {
        "num_samples": int(len(samples)),
        "avg_power_linear": power_linear,
        "avg_power_db": float(power_db),
        "peak_freq_offset_hz": peak_freq_offset_hz,
    }

    print("[RX] Result:")
    print(json.dumps(result, indent=2))

    with open("/tmp/rx_result.json", "w") as f:
        json.dump(result, f, indent=2)

    print("[RX] Saved /tmp/rx_result.json")

if __name__ == "__main__":
    main()