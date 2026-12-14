#!/usr/bin/env python3
"""Run the GeoJeV test-suite (no test framework needed, no GPU, no models):

    python tests/run_tests.py

Every test_*.py file next to this script defines TESTS, a list of callables
or (name, callable) pairs.  A test passes when it returns without raising.
"""
import importlib.util
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.dont_write_bytecode = True


def main():
    files = sorted(f for f in os.listdir(HERE)
                   if f.startswith("test_") and f.endswith(".py"))
    total_ok = total_failed = 0
    for name in files:
        spec = importlib.util.spec_from_file_location(name[:-3], os.path.join(HERE, name))
        mod = importlib.util.module_from_spec(spec)
        t0 = time.time()
        try:
            spec.loader.exec_module(mod)
        except Exception:  # noqa: BLE001
            total_failed += 1
            print(f"FAIL  {name}: could not be imported")
            traceback.print_exc()
            continue
        ok = failed = 0
        for item in mod.TESTS:
            test_name, func = item if isinstance(item, tuple) else (item.__name__, item)
            try:
                func()
                ok += 1
            except Exception:  # noqa: BLE001
                failed += 1
                print(f"FAIL  {name}::{test_name}")
                traceback.print_exc(limit=3)
        print(f"{'ok  ' if not failed else 'FAIL'}  {name:28s} {ok} passed, {failed} failed "
              f"({time.time() - t0:.1f}s)")
        total_ok += ok
        total_failed += failed
    print(f"\n{total_ok} passed, {total_failed} failed")
    sys.exit(1 if total_failed else 0)


if __name__ == "__main__":
    main()
