#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/experiment/main.yaml}"

osteotwin fit-surrogate --config "${CONFIG}"
osteotwin fit-twin --config "${CONFIG}"
osteotwin fit-planner --config "${CONFIG}"
