"""Fixed continuous-record anti-alias sensitivity, before event extraction."""

from dataclasses import replace

import numpy as np
from scipy.signal import butter, buttord, sosfiltfilt, sosfreqz


FILTER_SPEC = {
    "family": "Butterworth SOS forward-backward",
    "passband_edge_hz": 0.5,
    "stopband_edge_hz": 1.0,
    "final_passband_loss_db": 0.1,
    "final_stopband_attenuation_db": 60.0,
    "padding_seconds": 30.0,
    "padding_kind": "odd",
    "scope": "whole individual continuous recording; no cross-record padding",
    "highpass_added": False,
    "target_sampling_rate_hz": 2.0,
}


def design_filter(fs):
    if fs <= 2 * FILTER_SPEC["stopband_edge_hz"]:
        raise ValueError("anti-alias source sampling rate must exceed 2 Hz")
    order, cutoff = buttord(
        FILTER_SPEC["passband_edge_hz"], FILTER_SPEC["stopband_edge_hz"],
        FILTER_SPEC["final_passband_loss_db"] / 2,
        FILTER_SPEC["final_stopband_attenuation_db"] / 2, fs=fs,
    )
    sos = butter(order, cutoff, btype="lowpass", fs=fs, output="sos")
    return order, cutoff, sos


def filter_report(fs):
    order, cutoff, sos = design_filter(fs)
    frequency, response = sosfreqz(sos, worN=65536, fs=fs)
    attenuation = -40 * np.log10(np.maximum(np.abs(response), 1e-150))
    return {
        **FILTER_SPEC, "source_sampling_rate_hz": float(fs),
        "single_pass_order": int(order), "single_pass_cutoff_hz": float(cutoff),
        "sos": sos.tolist(), "padlen_samples": int(round(30 * fs)),
        "measured_passband_loss_db": float(attenuation[frequency <= 0.5].max()),
        "measured_stopband_attenuation_db": float(attenuation[frequency >= 1].min()),
    }


def filter_continuous(values, fs):
    values = np.asarray(values)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("expected finite time-by-channel recording")
    _, _, sos = design_filter(fs)
    padlen = int(round(FILTER_SPEC["padding_seconds"] * fs))
    if len(values) <= padlen:
        raise ValueError("recording too short for fixed 30-second padding")
    return sosfiltfilt(sos, values.astype(np.float64), axis=0,
                      padtype="odd", padlen=padlen).astype(np.float32)


def antialias_recording(recording):
    return replace(recording, hbo=filter_continuous(recording.hbo, recording.sampling_rate_hz),
                   hbr=filter_continuous(recording.hbr, recording.sampling_rate_hz))
