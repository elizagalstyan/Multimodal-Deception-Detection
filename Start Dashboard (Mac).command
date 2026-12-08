#!/bin/bash
# Double-click this file in Finder to start the Phase 1 dashboard.
# (First time only: right-click > Open, because macOS asks before running downloaded scripts.)
cd "$(dirname "$0")"
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate phase1 || { echo "Create the environment first:  conda env create -f environment.yml"; read -r; exit 1; }
fi
if ! docker info >/dev/null 2>&1; then
  echo "Note: Docker Desktop is not running. Start it before running S4 (OpenFace)."
fi
python start_dashboard.py
