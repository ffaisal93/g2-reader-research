#!/usr/bin/env bash
set -euo pipefail
# Immutable upstream image recorded in the original local container labels.
# The study overlays are separate archived files and must also be restored.
apptainer build "${1:-vllm-study.sif}" docker://rocm/vllm@sha256:04b7c83e7fec4ea0e6d38fd77025aa39b5f7d0a61ecd49a977f1a520616fdbab
