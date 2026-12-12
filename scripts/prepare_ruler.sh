#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
    echo 'Usage: prepare_ruler.sh MODEL_DIRECTORY OUTPUT_DIRECTORY MAX_LENGTH SAMPLES' >&2
    exit 2
fi

model_dir="$(cd "$1" && pwd)"
mkdir -p "$2"
output_dir="$(cd "$2" && pwd)"
ruler_dir="$(cd "$(dirname "$0")/../third_party/checkouts/RULER/scripts" && pwd)"
python_bin="$(command -v python)"
cd "$ruler_dir"
"$python_bin" data/prepare.py --save_dir "$output_dir" --benchmark synthetic \
    --task niah_single_1 --subset test --tokenizer_path "$model_dir" --tokenizer_type hf \
    --max_seq_length "$3" --model_template_type base --num_samples "$4" --random_seed 6202
