from __future__ import annotations

import unittest
from zipfile import ZipInfo

from scripts.data.download_fine_mi_fnirs import is_selected_member, safe_relative_path, selected_infos


class FineMIDownloadTests(unittest.TestCase):
    def test_selection_keeps_only_fnirs_and_repository_location_file(self) -> None:
        infos = [
            ZipInfo("FineMI/subject1/fNIRS/block1/NIRS.hdr"),
            ZipInfo("FineMI/subject1/EEG/block1.cnt"),
            ZipInfo("FineMI/subject18/fNIRS/block8/NIRS.wl1"),
            ZipInfo("FineMI/channel_location_64_neuroscan.locs"),
            ZipInfo("FineMI/subject1/fNIRS/"),
        ]

        selected = selected_infos(infos)

        self.assertEqual(
            [info.filename for info in selected],
            [
                "FineMI/subject1/fNIRS/block1/NIRS.hdr",
                "FineMI/subject18/fNIRS/block8/NIRS.wl1",
                "FineMI/channel_location_64_neuroscan.locs",
            ],
        )

    def test_subject_filter_does_not_include_other_subjects(self) -> None:
        self.assertTrue(is_selected_member("FineMI/subject3/fNIRS/block1/NIRS.evt", subject=3))
        self.assertFalse(is_selected_member("FineMI/subject4/fNIRS/block1/NIRS.evt", subject=3))
        self.assertFalse(is_selected_member("FineMI/subject3/EEG/block1.cnt", subject=3))

    def test_archive_paths_are_stripped_and_traversal_is_rejected(self) -> None:
        self.assertEqual(
            safe_relative_path("FineMI/subject2/fNIRS/block1/NIRS.hdr").as_posix(),
            "subject2/fNIRS/block1/NIRS.hdr",
        )
        with self.assertRaises(ValueError):
            safe_relative_path("FineMI/../outside.txt")


if __name__ == "__main__":
    unittest.main()
