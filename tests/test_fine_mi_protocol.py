from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.data.download_fine_mi_labels import parse_matlab_label_tail
from src.data.fine_mi import (
    FINE_MI_LABELS,
    FineMIHemodynamicConfig,
    align_pairwise_official_labels,
    extract_baseline_corrected_windows,
    pairwise_label_signature,
    read_nirx_events,
)


class FineMIProtocolTests(unittest.TestCase):
    def test_matlab_tail_parser_reads_terminal_int64_label_matrix(self) -> None:
        labels = list(FINE_MI_LABELS) * 40
        matrix = b"".join(
            [
                self._element(6, struct.pack("<II", 14, 0)),
                self._element(5, struct.pack("<ii", 1, 320)),
                self._element(1, b"label"),
                self._element(12, struct.pack("<320q", *labels)),
            ]
        )
        fragment = b"earlier payload" + struct.pack("<II", 14, len(matrix)) + matrix

        self.assertEqual(parse_matlab_label_tail(fragment), labels)

    def test_matlab_tail_parser_rejects_unbalanced_labels(self) -> None:
        labels = [1] * 320
        matrix = b"".join(
            [
                self._element(6, struct.pack("<II", 14, 0)),
                self._element(5, struct.pack("<ii", 1, 320)),
                self._element(1, b"label"),
                self._element(12, struct.pack("<320q", *labels)),
            ]
        )
        fragment = struct.pack("<II", 14, len(matrix)) + matrix

        with self.assertRaises(ValueError):
            parse_matlab_label_tail(fragment)

    def test_nirx_event_decoder_uses_binary_trigger_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "NIRS.evt"
            path.write_text("100\t1\t0\t0\t0\t0\t0\t0\t0\n200\t0\t0\t0\t1\t0\t0\t0\t0\n")
            samples, labels = read_nirx_events(path)

        np.testing.assert_array_equal(samples, [100, 200])
        np.testing.assert_array_equal(labels, [1, 8])

    def test_pairwise_official_sequence_localizes_cross_pair_trigger_error(self) -> None:
        rng = np.random.default_rng(0)
        blocks = []
        for _ in range(8):
            block = np.repeat(np.arange(1, 9, dtype=np.int64), 5)
            rng.shuffle(block)
            blocks.append(block)
        expected = np.concatenate(blocks)
        raw = expected.copy()
        raw[np.flatnonzero(raw == 7)[11]] = 6

        corrected = align_pairwise_official_labels(raw, pairwise_label_signature(expected))

        np.testing.assert_array_equal(corrected, expected)

    def test_event_windows_remove_pre_event_constant_offset(self) -> None:
        config = FineMIHemodynamicConfig(
            baseline_start_s=-2.0,
            baseline_end_s=0.0,
            response_start_s=0.0,
            response_end_s=3.0,
        )
        signal = np.full((100, 2), 7.0, dtype=np.float32)
        signal[50:80, 0] += np.arange(30, dtype=np.float32)

        windows = extract_baseline_corrected_windows(
            signal,
            [50],
            sampling_rate_hz=10.0,
            config=config,
        )

        self.assertEqual(windows.shape, (1, 30, 2))
        np.testing.assert_allclose(windows[0, :, 0], np.arange(30, dtype=np.float32))
        np.testing.assert_allclose(windows[0, :, 1], 0.0)

    @staticmethod
    def _element(element_type: int, payload: bytes) -> bytes:
        return struct.pack("<II", element_type, len(payload)) + payload + b"\0" * (-len(payload) % 8)


if __name__ == "__main__":
    unittest.main()
