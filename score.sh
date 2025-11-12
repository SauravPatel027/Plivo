#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python3}

echo "[1/4] Export + quantize DistilBERT → ONNX"
$PYTHON_BIN -m src.export_onnx --model distilbert-base-uncased --max_length 64 --out models/distilbert-base-uncased.onnx --quant_out models/distilbert-base-uncased.int8.onnx

echo "[2/4] Run correction pipeline"
$PYTHON_BIN run_pipeline.py --onnx models/distilbert-base-uncased.int8.onnx

echo "[3/4] Evaluate metrics"
$PYTHON_BIN evaluate.py --pred out/corrected.jsonl --gold data/gold.jsonl --names data/names_lexicon.txt

echo "[4/4] Measure latency"
$PYTHON_BIN measure_latency.py --onnx models/distilbert-base-uncased.int8.onnx --runs 100 --warmup 10
