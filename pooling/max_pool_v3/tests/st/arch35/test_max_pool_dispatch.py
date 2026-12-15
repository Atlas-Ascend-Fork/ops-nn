# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ascend 950 device regression. Source CANN and put ops-test-kit on PYTHONPATH."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import ttk


class MaxPoolDispatchTest(unittest.TestCase):
    def test_nhwc_attribute_with_nd_input(self):
        # The TF AICPU kernel can return identical values. Check the actual task.
        case = Path(__file__).with_name("max_pool_dispatch.csv")
        with case.open(newline="") as stream:
            name = next(csv.DictReader(stream))["testcase_name"]
        profile = Path(ttk.__file__).resolve().parents[1] / "msprof" / "geir" / name
        previous = set(profile.rglob("op_summary_*.csv"))
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ttk",
                    "geir",
                    "-i",
                    str(case),
                    "-c",
                    "-d",
                    "-b",
                    "release",
                    "--run",
                    "2",
                    "--golden-mode",
                    "Disable",
                    "-o",
                    str(Path(directory) / "result.csv"),
                ],
                check=True,
            )

        observed = set()
        for summary in set(profile.rglob("op_summary_*.csv")) - previous:
            with summary.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["OP Type"] in ("MaxPool", "MaxPoolV3"):
                        self.assertEqual(
                            (row["OP Type"], row["Task Type"]),
                            ("MaxPoolV3", "AI_VECTOR_CORE"),
                        )
                        observed.add(row["OP State"])
        self.assertEqual(observed, {"static", "dynamic"})


if __name__ == "__main__":
    unittest.main()
