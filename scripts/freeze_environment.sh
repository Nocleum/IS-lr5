#!/usr/bin/env bash
set -euo pipefail
python -m pip freeze --all > requirements-lock.txt
printf 'Frozen active environment: %s (%s)\n' "$(python --version)" "$(command -v python)"
