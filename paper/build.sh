#!/usr/bin/env bash
# Build the report with tectonic (https://tectonic-typesetting.github.io).  The fixed date keeps the PDF reproducible.
set -euo pipefail
cd "$(dirname "$0")"
SOURCE_DATE_EPOCH=1798070400 tectonic handoff_canary.tex
