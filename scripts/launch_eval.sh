#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/experiment/main.yaml}"

osteotwin evaluate --config "${CONFIG}"
osteotwin simulate --config "${CONFIG}"
