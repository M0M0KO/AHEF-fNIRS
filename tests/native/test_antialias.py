import numpy as np
import pytest

from src.data.antialias import filter_continuous, filter_report


def test_frequency_contract():
    report = filter_report(15.625)
    assert report["measured_passband_loss_db"] <= 0.1
    assert report["measured_stopband_attenuation_db"] >= 60


def test_dc_and_shape():
    x = np.full((10000, 3), 2.5, dtype=np.float32)
    result = filter_continuous(x, 15.625)
    assert result.shape == x.shape
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, x, atol=1e-6)


def test_passband_and_alias_rejection():
    fs = 15.625
    t = np.arange(10000) / fs
    x = np.column_stack([np.sin(2*np.pi*f*t) for f in (0.1, 1.2)])
    result = filter_continuous(x, fs)[1000:-1000]
    ratio = np.std(result, axis=0) / np.std(x[1000:-1000], axis=0)
    assert 0.99 < ratio[0] < 1.01
    assert ratio[1] < 0.001


def test_short_or_nonfinite_record_rejected():
    with pytest.raises(ValueError):
        filter_continuous(np.zeros((100, 2)), 15.625)
    with pytest.raises(ValueError):
        filter_continuous(np.full((1000, 2), np.nan), 15.625)


def test_recording_transform_preserves_identity_and_source_arrays():
    from pathlib import Path
    from src.data.antialias import antialias_recording
    from src.data.label_protocol import NitrcRecording
    values = np.sin(np.arange(1000)[:, None] * 0.1).astype(np.float32)
    labels = np.zeros(1000, dtype=np.int64)
    original = NitrcRecording(path=Path("record.mat"), subject_id="Subject1", session_id="session1",
                              hbo=values, hbr=-values, labels=labels,
                              sampling_rate_hz=15.625, label_field="Tasks_labels")
    result = antialias_recording(original)
    assert result.labels is original.labels
    assert (result.path, result.subject_id, result.session_id) == (original.path, original.subject_id, original.session_id)
    np.testing.assert_array_equal(original.hbo, values)
    assert not np.shares_memory(result.hbo, original.hbo)


def test_variant_protocol_binds_portable_identity_without_training_changes(tmp_path):
    import json
    from scripts.ahef.run_antialias_sensitivity import make_protocols, ROOT
    from scripts.tcn.run_multiscale_tcn_loso import validate_identity_reference
    source = ROOT / "configs/multiscale_tcn_protocol.json"
    before = source.read_bytes()
    parent = json.loads(before)
    make_protocols(tmp_path)
    variant = json.loads((tmp_path / "tcn_protocol.json").read_text())
    validate_identity_reference(variant)
    assert variant["training"] == parent["training"]
    assert variant["models"] == parent["models"]
    assert variant["labels"] == parent["labels"]
    assert source.read_bytes() == before
