from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.evaluation.loso import resolve_record_path


class PortableSplitPathTests(unittest.TestCase):
    def test_raw_root_relocates_archived_absolute_record_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_root = root / "data" / "raw"
            resolved = resolve_record_path(
                "/old/machine/data/raw/hefmi_ich/files/example_epo.mat",
                project_root=root,
                raw_root=raw_root,
            )
            self.assertEqual(
                resolved,
                (raw_root / "hefmi_ich" / "files" / "example_epo.mat").resolve(),
            )

    def test_relative_data_raw_path_uses_requested_raw_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_root = root / "external_raw"
            resolved = resolve_record_path(
                "data/raw/nitrc_stroke_nirs/example.mat",
                project_root=root,
                raw_root=raw_root,
            )
            self.assertEqual(
                resolved,
                (raw_root / "nitrc_stroke_nirs" / "example.mat").resolve(),
            )


if __name__ == "__main__":
    unittest.main()
