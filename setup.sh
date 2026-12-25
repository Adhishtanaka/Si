#!/bin/bash
# Downloads the speech models (about 300 MB) into models/. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models
cd models

free_mb=$(df -m . | awk 'NR==2 {print $4}')
if [ "$free_mb" -lt 2000 ]; then
  echo "Need 2 GB of free disk, only ${free_mb} MB available." >&2
  exit 1
fi

base=https://github.com/k2-fsa/sherpa-onnx/releases/download

get() { # <url> <file>: resumes, and reconnects when the transfer stalls
  for _ in $(seq 30); do
    curl -fL -sS -Dex - --connect-timeout 20 --speed-limit 1000 --speed-time 20 -o "$2" "$1" && return
    sleep 2
  done
  echo "Could not download $1. Run ./setup.sh again to continue." >&2
  return 1
}

fetch() { # <release tag> <name>
  [ -f "$2/.done" ] && return
  echo "Downloading $2"
  get "$base/$1/$2.tar.bz2" "$2.tar.bz2"
  tar xjf "$2.tar.bz2"
  rm "$2.tar.bz2"
  touch "$2/.done"
}

fetch asr-models sherpa-onnx-whisper-base.en & whisper=$!
fetch tts-models sherpa-onnx-pocket-tts-int8-2026-01-26 & tts=$!
voice=https://huggingface.co/kyutai/tts-voices/resolve/main/voice-zero/bill_boerst.wav
for url in "$base/asr-models/silero_vad.onnx" "$voice"; do
  name=$(basename "$url")
  if [ ! -f "$name" ]; then
    get "$url" "$name.part"
    mv "$name.part" "$name"
  fi
done
wait "$whisper"
wait "$tts"

# Not used: the large Whisper files, and sample recordings.
rm -f sherpa-onnx-whisper-base.en/base.en-{encoder,decoder}.onnx
rm -rf sherpa-onnx-whisper-base.en/test_wavs sherpa-onnx-pocket-tts-int8-2026-01-26/test_wavs
echo "Models ready."
