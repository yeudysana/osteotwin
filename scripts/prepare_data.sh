#!/usr/bin/env bash
set -euo pipefail

echo "osteotwin ships deterministic synthetic stand-ins for restricted data."
echo "To wire in real sources, place them under data/ and adapt osteotwin/admission:"
echo "  - lower-limb CT meshes: https://doi.org/10.5281/zenodo.8270364 (CC-BY-NC-SA)"
echo "  - OrthoLoad in vivo forces: https://orthoload.com"
echo "  - MIMIC-IV v3.1 (credentialed): https://physionet.org/content/mimiciv/3.1/"
mkdir -p data
