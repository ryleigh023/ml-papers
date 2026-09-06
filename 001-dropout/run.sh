#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
pip install -r requirements.txt --quiet || pip install -r requirements.txt --quiet --break-system-packages
cd src
python train.py --config ../configs/base.yaml
