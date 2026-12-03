#!/bin/bash
# OT-BERT 工业协议分类服务，默认监听 8002

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

export MODEL_PATH="${MODEL_PATH:-models/finetune_diff.bin}"
export VOCAB_PATH="${VOCAB_PATH:-models/encryptd_vocab.txt}"
export CONFIG_PATH="${CONFIG_PATH:-models/bert_diff_noise_config.json}"
export LABELS_NUM="${LABELS_NUM:-10}"
export ENCODER="${ENCODER:-diff_transformer}"
export EMBEDDING="${EMBEDDING:-word_pos_seg}"
export SEQ_LENGTH="${SEQ_LENGTH:-128}"
export TOKENIZER="${TOKENIZER:-bert}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8002}"

echo "============================================="
echo " OT-BERT Industrial Protocol Classifier"
echo "============================================="
echo " Model:    $MODEL_PATH"
echo " Encoder:  $ENCODER"
echo " Labels:   $LABELS_NUM"
echo " Device:   CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo " Listen:   http://$HOST:$PORT"
echo " Docs:     http://$HOST:$PORT/docs"
echo "============================================="

PYTHON="${PYTHON:-python3}"

exec "$PYTHON" -m uvicorn app:app --host "$HOST" --port "$PORT" --timeout-keep-alive 300
