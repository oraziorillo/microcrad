#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$SCRIPT_DIR/data"
ZIP_FILE="$DATA_DIR/mnist-dataset.zip"

mkdir -p "$DATA_DIR"

echo "Downloading MNIST dataset from Kaggle..."
curl -L -o "$ZIP_FILE" \
  https://www.kaggle.com/api/v1/datasets/download/hojjatk/mnist-dataset

echo "Unzipping..."
unzip -o "$ZIP_FILE" -d "$DATA_DIR"

rm "$ZIP_FILE"

echo "Done. Data saved to $DATA_DIR"
