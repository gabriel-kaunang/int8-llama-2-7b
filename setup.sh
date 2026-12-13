#!/usr/bin/env bash
set -euo pipefail

python3 -m pip install -r requirements.txt
python3 -m pip install 'torch==2.14.0' --index-url https://download.pytorch.org/whl/cu126
