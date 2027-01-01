"""CPU-only regression tests; extract just the two pure/mockable runner methods."""
import ast
import contextlib
import io
from pathlib import Path
import unittest


class TestAccuracyGateThreshold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "runners" / "benchmark_runner.py"
        tree = ast.parse(source.read_text())
        runner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BenchmarkRunner")
        methods = [n for n in runner.body if isinstance(n, ast.FunctionDef)
                   and n.name in ("_run_accuracy_scenario", "_accuracy_gate_threshold")]
        harness = ast.ClassDef(name="Harness", bases=[], keywords=[], body=methods, decorator_list=[])
        ns = {"Path": Path}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[harness], type_ignores=[])),
                     str(source), "exec"), ns)
        cls.harness = ns["Harness"]

    def check_score(self, precision, score, expected, suite=None):
        obj = self.harness()
        obj._effective_precision = precision
        obj._load_accuracy_questions = lambda _: list(range(100))
        obj._get_framework_name = lambda: "mock"
        obj._load_accuracy_baseline_for_format = lambda model, fmt: .59
        obj._write_accuracy_artifacts = lambda *a: None
        obj._score_accuracy_questions = lambda _: (score, round(score * 100), 100, [], [])
        if suite is None:
            suite = {"accuracy_thresholds": {"W8A8": .04}, "model_id": "mock"}
        with contextlib.redirect_stdout(io.StringIO()):
            result = obj._run_accuracy_scenario(suite, Path("."))
        self.assertEqual(result["valid"], expected)

    def test_w8a8_boundary_pass(self):
        self.check_score("W8A8", .55, True)

    def test_w8a8_below_boundary_fail(self):
        self.check_score("W8A8", .54, False)

    def test_unlisted_format_keeps_default(self):
        self.check_score("BF16", .55, False)
        self.check_score("BF16", .56, True)

    def test_other_suite_explicit_threshold(self):
        self.check_score("BF16", .49, True, {"accuracy_threshold_delta": .10})
        self.check_score("BF16", .48, False, {"accuracy_threshold_delta": .10})


if __name__ == "__main__":
    unittest.main()
