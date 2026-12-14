"""Offline parser tests; no vendor libraries or accelerator needed."""
import unittest
from unittest.mock import patch

from runners.platforms import enflame

SAMPLE = """
| EFSMI: 1.7.0.14          Driver Ver: 1.9.29                                 |
| 0      Enflame S60          | 33.6.5            | 00:cc:00.0  Enable        |
| 73℃    LP1      121W / 300W | 42976MiB  Disable | 0%          REDACTED      |
| 1      Enflame S60          | 33.6.5            | 00:dd:00.0  Enable        |
| 65℃    LP1      98W / 300W  | 42976MiB  Disable | 0%          REDACTED      |
"""

class TestEnflamePlatform(unittest.TestCase):
    def test_parse_two_devices(self):
        devices, watts = enflame._parse_efsmi(SAMPLE)
        self.assertEqual([d["index"] for d in devices], [0, 1])
        self.assertEqual(devices[0]["name"], "Enflame S60")
        self.assertEqual(devices[0]["driver_version"], "1.9.29")
        self.assertEqual(devices[0]["firmware_version"], "33.6.5")
        self.assertEqual(devices[0]["memory_gb"], round(42976 / 1024, 2))
        self.assertEqual(watts, [121.0, 98.0])
        self.assertNotIn("serial", devices[0])

    def test_empty(self):
        self.assertEqual(enflame._parse_efsmi(""), ([], []))

    def test_power(self):
        with patch.object(enflame, "_read_efsmi", return_value=SAMPLE):
            self.assertEqual(enflame.sample_power_watts(), 219.0)

    def test_partial_row_is_not_total_power(self):
        partial = SAMPLE.rsplit("\n", 2)[0]
        with patch.object(enflame, "_read_efsmi", return_value=partial):
            self.assertIsNone(enflame.sample_power_watts())

if __name__ == "__main__":
    unittest.main()
