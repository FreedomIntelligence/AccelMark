"""Unit tests for Huawei Ascend NPU platform parsing and power sampling."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from runners.platforms import ascend

_TABLE_910B2 = """\
+--------------------------------------------------------------------------------------------------------+
| npu-smi 24.1.0                   Version: 24.1.0                                                       |
+-------------------------------+-----------------+------------------------------------------------------+
| NPU     Name                  | Health          | Power(W)    Temp(C)           Hugepages-Usage(page)  |
| Chip    Device                | Bus-Id          | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)          |
+===============================+=================+======================================================+
| 7       910B2                 | OK              | 96.5        49                0    / 0               |
| 0       0                     | 0000:42:00.0    | 0           0    / 0          3389 / 65536           |
+===============================+=================+======================================================+
"""

_TABLE_910B3_SPACED = """\
+--------------------------------------------------------------------------------------------------------+
| NPU     Name                  | Health          | Power(W)    Temp(C)           Hugepages-Usage(page)  |
| Chip    Device                | Bus-Id          | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)          |
+===============================+=================+======================================================+
| 3       Ascend 910B3          | OK              | 96.5        45                0    / 0               |
| 0       0                     | 0000:C1:00.0    | 12          0    / 0          4096 / 65536           |
+===============================+=================+======================================================+
"""

_TABLE_910C_GENERIC = """\
+--------------------------------------------------------------------------------------------------------+
| 0       Ascend910             | OK              | 112.0       50                0    / 0               |
| 0       0                     | 0000:11:00.0    | 0           0    / 0          1024 / 65536           |
+===============================+=================+======================================================+
"""

_TABLE_8CARD = """\
+--------------------------------------------------------------------------------------------------------+
| 0       910B2                 | OK              | 80.5        44                0    / 0               |
| 0       0                     | 0000:01:00.0    | 0           0    / 0          1024 / 65536           |
+-------------------------------+-----------------+------------------------------------------------------+
| 1       910B2                 | OK              | 85.2        45                0    / 0               |
| 0       1                     | 0000:02:00.0    | 0           0    / 0          1024 / 65536           |
+-------------------------------+-----------------+------------------------------------------------------+
| 2       910B2                 | OK              | 90.0        46                0    / 0               |
| 0       2                     | 0000:03:00.0    | 0           0    / 0          1024 / 65536           |
+===============================+=================+======================================================+
"""

_TABLE_NA_POWER = """\
+--------------------------------------------------------------------------------------------------------+
| 0       Ascend 910B3          | OK              | NA          45                0    / 0               |
| 0       0                     | 0000:C1:00.0    | 0           0    / 0          1024 / 65536           |
+===============================+=================+======================================================+
"""


class TestAscendPlatform(unittest.TestCase):
    def test_parse_standard_910b2(self) -> None:
        accs = ascend._parse_npu_smi_table(_TABLE_910B2, "24.1.0")
        self.assertEqual(len(accs), 1)
        a = accs[0]
        self.assertEqual(a["index"], 7)
        self.assertEqual(a["name"], "Huawei Ascend 910B2")
        self.assertEqual(a["memory_gb"], 64.0)
        self.assertTrue(a["supports_bf16"])
        self.assertEqual(a["bus_id"], "0000:42:00.0")

    def test_parse_spaced_ascend_910b3(self) -> None:
        accs = ascend._parse_npu_smi_table(_TABLE_910B3_SPACED, "25.0.0")
        self.assertEqual(len(accs), 1)
        a = accs[0]
        self.assertEqual(a["index"], 3)
        self.assertEqual(a["name"], "Huawei Ascend 910B3")
        self.assertEqual(a["memory_gb"], 64.0)
        self.assertTrue(a["supports_bf16"])
        self.assertEqual(a["bus_id"], "0000:C1:00.0")

    def test_preserve_generic_ascend910_name(self) -> None:
        accs = ascend._parse_npu_smi_table(_TABLE_910C_GENERIC, "25.5.0")
        self.assertEqual(len(accs), 1)
        self.assertEqual(accs[0]["name"], "Huawei Ascend Ascend910")
        self.assertIn("ascend910", accs[0]["name"].lower())

    def test_sample_power_single_card_remapped_container_id(self) -> None:
        with (
            mock.patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0"}, clear=False),
            mock.patch("subprocess.check_output", return_value=_TABLE_910B3_SPACED),
        ):
            self.assertEqual(ascend.sample_power_watts(), 96.5)

    def test_sample_power_multi_card_exact_visible_indices(self) -> None:
        with (
            mock.patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0,1"}, clear=False),
            mock.patch("subprocess.check_output", return_value=_TABLE_8CARD),
        ):
            self.assertEqual(ascend.sample_power_watts(), 165.7)

    def test_sample_power_multi_card_fallback_subset(self) -> None:
        with (
            mock.patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "7,8"}, clear=False),
            mock.patch("subprocess.check_output", return_value=_TABLE_8CARD),
        ):
            self.assertEqual(ascend.sample_power_watts(), 165.7)

    def test_sample_power_na_returns_none(self) -> None:
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch("subprocess.check_output", return_value=_TABLE_NA_POWER),
        ):
            os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)
            self.assertIsNone(ascend.sample_power_watts())

    def test_parse_single_chip_id_row2(self) -> None:
        table = (
            "| 7     910B2               | OK            | 96.5        49                0    / 0             |\n"
            "| 0                         | 0000:42:00.0  | 15          0    / 0          3389 / 65536         |\n"
        )
        accs = ascend._parse_npu_smi_table(table, "24.1.0")
        self.assertEqual(len(accs), 1)
        self.assertEqual(accs[0]["bus_id"], "0000:42:00.0")
        self.assertEqual(accs[0]["memory_gb"], 64.0)
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch("subprocess.check_output", return_value=table),
        ):
            os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)
            self.assertEqual(ascend.sample_power_watts(), 96.5)

    def test_detect_runtime_version_cann93_symlink(self) -> None:
        with (
            mock.patch.dict(os.environ, {"ASCEND_HOME_PATH": "/usr/local/Ascend/cann-9.3.0.P253"}, clear=False),
            mock.patch.object(ascend.Path, "exists", return_value=False),
            mock.patch.object(ascend.Path, "resolve", return_value=ascend.Path("/usr/local/Ascend/cann-9.3.0.P253")),
        ):
            self.assertEqual(ascend.detect_runtime_version(), "CANN 9.3.0.P253")


if __name__ == "__main__":
    unittest.main()
