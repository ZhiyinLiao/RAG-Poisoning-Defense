import tempfile
import unittest
from pathlib import Path

from rag_pilot.files import checksum, write_rows
from rag_formal.report.__main__ import report, stage_totals


class FormalReportTests(unittest.TestCase):
    def test_shared_stage_cost_is_counted_once_in_physical_cost(self):
        shared = {"seconds": 1.5, "output_tokens": 7}
        execution = {"site": "ycrc-bouchet", "deepseek_device": "cuda:0", "job_id": "123"}
        rows = [
            {"condition": "clean", "method": method, "references": {"generation": "shared.json"},
             "cost": {"generation": shared}, "execution": {"generation": execution}}
            for method in ("baseline", "defense")
        ]
        physical, logical, jobs = stage_totals(rows)
        self.assertEqual(physical["generation"], {"shared.json": shared})
        self.assertEqual(logical[("clean", "baseline")], [1.5, 7])
        self.assertEqual(logical[("clean", "defense")], [1.5, 7])
        self.assertEqual(jobs, {"123"})

    def test_report_rejects_partial_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            records_path = directory / "records.jsonl"
            write_rows(records_path, [])
            state = {"mode": "formal", "config": {"config_id": "test"}}
            metrics = {"mode": "formal", "config_id": "test", "checks": {"logical_record_count": 0},
                       "record_refs": {"sha256": checksum(records_path)}}
            with self.assertRaisesRegex(ValueError, "1,200"):
                report(directory, state, metrics, {}, [], [], {}, None)
            self.assertFalse((directory / "report.md").exists())
