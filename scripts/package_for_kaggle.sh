#!/usr/bin/env bash
# Build mumu-src.zip for upload as a private Kaggle Dataset.
#
# Cloning from GitHub inside the notebook is usually simpler. Use this when the
# repo is private, when the notebook has no internet, or to ship the exact
# working tree rather than the last commit.
set -euo pipefail

cd "$(dirname "$0")/.."

OUT="mumu-src.zip"
STAGE="kaggle_upload"

rm -rf "$STAGE" "$OUT"
mkdir -p "$STAGE"

# Source, data and scripts only. No checkpoints, no corpora, no caches.
cp -r src "$STAGE/"
cp -r scripts "$STAGE/"
# The notebook runs tests/test_losses.py before training.
cp -r tests "$STAGE/"
cp -r data "$STAGE/" 2>/dev/null || true
cp -r examples "$STAGE/" 2>/dev/null || true
cp requirements-kaggle.txt pyproject.toml README.md "$STAGE/" 2>/dev/null || true
cp notebooks/KAGGLE.md "$STAGE/" 2>/dev/null || true

find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" -name '*.pyc' -delete 2>/dev/null || true
rm -rf "$STAGE/data/corpora" "$STAGE/data/processed" 2>/dev/null || true

( cd "$STAGE" && zip -qr "../$OUT" . )
rm -rf "$STAGE"

SIZE=$(du -h "$OUT" | cut -f1)
echo "built $OUT ($SIZE)"
echo
echo "Upload it:"
echo "  1. kaggle.com/datasets, New Dataset, upload $OUT"
echo "  2. Title it 'mumu-src'. Keep it PRIVATE."
echo "  3. In the notebook: Add Input, Datasets, mumu-src"
echo "  4. First cell:"
echo "       import sys; sys.path.insert(0, '/kaggle/input/mumu-src/src')"
echo
echo "Re-run this and use 'Update' on the dataset page to push a new version."
