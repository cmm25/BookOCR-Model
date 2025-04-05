import os
import sys
import unittest
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)


def run_tests():
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    test_suite = unittest.defaultTestLoader.discover(tests_dir)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run BookOCR tests")
    parser.add_argument(
        "--module", help="Run tests only for specified module (core, utils, onnx)")
    args = parser.parse_args()
    if args.module:
        module_dir = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), args.module)
        if not os.path.isdir(module_dir):
            print(f"Error: Module '{args.module}' not found")
            sys.exit(1)

        test_suite = unittest.defaultTestLoader.discover(module_dir)
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(test_suite)
        sys.exit(0 if result.wasSuccessful() else 1)
    sys.exit(run_tests())
