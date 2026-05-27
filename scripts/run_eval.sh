#!/bin/bash
set -e
cd "$(dirname "$0")/.."
pip install -q -r evaluation/requirements.txt
cd evaluation
python eval_suite.py "$@"
LATEST=$(ls -t eval_results_*.json 2>/dev/null | head -1)
if [ -n "$LATEST" ]; then python visualize_results.py "$LATEST"; else python visualize_results.py; fi
