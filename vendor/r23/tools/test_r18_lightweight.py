#!/usr/bin/env python3
"""Run isolated R18 stdlib tests; this does NOT test Torch or FreeCAD integration."""
import argparse
import importlib.util
import inspect
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TEST_FILES = (
    "test_repair_search_r18.py",
    "test_geometry_repair_r18.py",
    "test_geometry_repair_search_r18.py",
    "test_profile_structure_counts_r18.py",
    "test_search_boundary_phase1.py",
)


def function_case(function):
    parameters = list(inspect.signature(function).parameters)
    if not parameters:
        return function
    if parameters != ["tmp_path"]:
        raise RuntimeError("Unsupported test fixture: " + function.__name__)
    def with_temporary_directory():
        with tempfile.TemporaryDirectory(prefix="cad_r18_test_") as directory:
            function(Path(directory))
    return with_temporary_directory


def run_module(filename):
    spec = importlib.util.spec_from_file_location("r18_lightweight_tests", ROOT / "tests" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    for name, function in vars(module).items():
        if name.startswith("test_") and callable(function):
            suite.addTest(unittest.FunctionTestCase(function_case(function), description=name))
    if suite.countTestCases() == 0:
        raise RuntimeError("No tests discovered: " + filename)
    return 0 if unittest.TextTestRunner(verbosity=2, buffer=True).run(suite).wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", choices=TEST_FILES)
    args = parser.parse_args()
    if args.module:
        return run_module(args.module)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for filename in TEST_FILES:
        print("\n== " + filename + " ==", flush=True)
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--module", filename], cwd=ROOT, env=env)
        if result.returncode:
            return result.returncode
    print("R18_LIGHTWEIGHT_TESTS=PASS (CPU/stdlib only; server smoke still required)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
