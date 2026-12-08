"""Run the deterministic, model-free tests required by LR5 section 3.3."""
import subprocess, sys
raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "-q", "tests/test_fault_runtime.py", "tests/test_metrics.py"]))
