#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-$PROJECT_DIR/data}"
PROCESSED_DIR="${PROCESSED_DIR:-$DATA_ROOT/toy_processed}"
OUTPUTS_DIR="${OUTPUTS_DIR:-$PROJECT_DIR/outputs}"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_DIR/results}"
REPORTS_DIR="${REPORTS_DIR:-$PROJECT_DIR/reports}"
LOGS_DIR="${LOGS_DIR:-$PROJECT_DIR/logs}"

VIDEO_PATH="${VIDEO_PATH:-$DATA_ROOT/toy.mp4}"
FRAMES_TARGET="${FRAMES_TARGET:-300}"
ITERATIONS="${ITERATIONS:-7000}"
MODELS="${MODELS:-nerfacto,splatfacto}"
VIS="${VIS:-tensorboard}"
CONDA_ENV="${CONDA_ENV:-nerf-toy}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SPLIT_STRATEGY="${SPLIT_STRATEGY:-interleaved}"
COLMAP_MATCHER="${COLMAP_MATCHER:-}"
PROCESS_EXTRA_ARGS="${PROCESS_EXTRA_ARGS:-}"

RUN_SETUP=0
FORCE_PROCESS=0
CLEAN_PROCESS=0
RUN_VALIDATION=1
RUN_TEST=1
QUICK=0
SKIP_TRAIN=0

usage() {
  cat <<'USAGE'
Usage:
  bash run_toy_nvs.sh --video ./data/toy.mp4

Common options:
  --setup              Install Ubuntu packages and Python dependencies into a conda env.
  --video PATH         Path to toy.mp4. Default: data/toy.mp4
  --quick              Quick smoke test: 120 frames, 1000 iterations.
  --frames N           Number of frames for ns-process-data. Default: 300
  --iters N            Training iterations per run. Default: 7000
  --models LIST        Comma-separated models. Default: nerfacto,splatfacto
  --split-strategy S   Frame split strategy: interleaved or sequential. Default: interleaved
  --colmap-matcher M   Pass --matching-method to ns-process-data, for example sequential or exhaustive.
  --process-extra "A"  Extra ns-process-data args, passed after built-in args.
  --val-only           Train/evaluate validation split only.
  --test-only          Train/evaluate test split only.
  --skip-train         Only process data, create splits, and summarize existing results.
  --force-process      Re-run ns-process-data even if transforms.json already exists.
  --clean-process      Remove processed/split data before running ns-process-data.
  -h, --help           Show help.

Environment overrides:
  DATA_ROOT, PROCESSED_DIR, OUTPUTS_DIR, RESULTS_DIR, REPORTS_DIR, LOGS_DIR
  VIDEO_PATH, FRAMES_TARGET, ITERATIONS, MODELS, VIS, CONDA_ENV, PYTHON_BIN
  SPLIT_STRATEGY, COLMAP_MATCHER, PROCESS_EXTRA_ARGS
USAGE
}

log() {
  printf '\n[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

fail() {
  printf '\nERROR: %s\n' "$*" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || fail "Missing command: $1"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --setup)
      RUN_SETUP=1
      shift
      ;;
    --video)
      VIDEO_PATH="$2"
      shift 2
      ;;
    --quick)
      QUICK=1
      FRAMES_TARGET=120
      ITERATIONS=1000
      shift
      ;;
    --frames)
      FRAMES_TARGET="$2"
      shift 2
      ;;
    --iters)
      ITERATIONS="$2"
      shift 2
      ;;
    --models)
      MODELS="$2"
      shift 2
      ;;
    --split-strategy)
      SPLIT_STRATEGY="$2"
      shift 2
      ;;
    --colmap-matcher)
      COLMAP_MATCHER="$2"
      shift 2
      ;;
    --process-extra)
      PROCESS_EXTRA_ARGS="$2"
      shift 2
      ;;
    --val-only)
      RUN_VALIDATION=1
      RUN_TEST=0
      shift
      ;;
    --test-only)
      RUN_VALIDATION=0
      RUN_TEST=1
      shift
      ;;
    --skip-train)
      SKIP_TRAIN=1
      shift
      ;;
    --force-process)
      FORCE_PROCESS=1
      shift
      ;;
    --clean-process)
      CLEAN_PROCESS=1
      FORCE_PROCESS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      fail "Unknown option: $1"
      ;;
  esac
done

setup_env() {
  log "Installing system dependencies with apt."
  sudo apt-get update
  sudo apt-get install -y git ffmpeg colmap build-essential ninja-build

  if ! command -v conda >/dev/null 2>&1; then
    fail "conda is not installed. Install Miniconda or Mambaforge first, then rerun with --setup."
  fi

  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  if ! conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
    conda create -n "$CONDA_ENV" -y python=3.8
  fi
  conda activate "$CONDA_ENV"
  PYTHON_BIN=python

  log "Installing PyTorch, CUDA toolkit, tiny-cuda-nn, and Nerfstudio."
  python -m pip install --upgrade pip setuptools wheel
  python -m pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118
  conda install -y -c "nvidia/label/cuda-11.8.0" cuda-toolkit
  python -m pip install ninja
  python -m pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
  python -m pip install nerfstudio
}

check_env() {
  require_command "$PYTHON_BIN"
  require_command ffmpeg
  require_command ffprobe
  require_command colmap
  require_command ns-process-data
  require_command ns-train
  require_command ns-eval
}

video_frame_count() {
  ffprobe -v error \
    -select_streams v:0 \
    -count_frames \
    -show_entries stream=nb_read_frames \
    -of default=nokey=1:noprint_wrappers=1 \
    "$VIDEO_PATH" 2>/dev/null | head -n 1
}

clean_processed_data() {
  local target

  mkdir -p "$DATA_ROOT"
  for target in "$PROCESSED_DIR" "$DATA_ROOT/toy_val_dataset" "$DATA_ROOT/toy_test_dataset"; do
    [[ -e "$target" ]] || continue
    case "$(realpath -m "$target")" in
      "$(realpath -m "$DATA_ROOT")"/*)
        log "Removing old generated data: $target"
        rm -rf "$target"
        ;;
      *)
        fail "Refusing to remove path outside DATA_ROOT: $target"
        ;;
    esac
  done
}

process_video() {
  mkdir -p "$DATA_ROOT" "$OUTPUTS_DIR" "$RESULTS_DIR" "$REPORTS_DIR" "$LOGS_DIR"
  [[ -f "$VIDEO_PATH" ]] || fail "Video not found: $VIDEO_PATH"

  if [[ "$CLEAN_PROCESS" -eq 1 ]]; then
    clean_processed_data
  fi

  if [[ -f "$PROCESSED_DIR/transforms.json" && "$FORCE_PROCESS" -eq 0 ]]; then
    log "Found existing processed dataset: $PROCESSED_DIR"
    return
  fi

  local total_frames
  total_frames="$(video_frame_count || true)"
  if [[ "$total_frames" =~ ^[0-9]+$ && "$FRAMES_TARGET" -ge "$total_frames" ]]; then
    log "Requested $FRAMES_TARGET frames, but the video has about $total_frames frames. Nerfstudio will extract all frames; for COLMAP, 120-300 sharper/key frames often work better than every frame."
  fi

  log "Processing video with Nerfstudio: $VIDEO_PATH"
  local process_cmd=(
    ns-process-data video
    --data "$VIDEO_PATH"
    --output-dir "$PROCESSED_DIR"
    --num-frames-target "$FRAMES_TARGET"
  )
  if [[ -n "$COLMAP_MATCHER" ]]; then
    process_cmd+=(--matching-method "$COLMAP_MATCHER")
  fi
  if [[ -n "$PROCESS_EXTRA_ARGS" ]]; then
    # shellcheck disable=SC2206
    local extra_args=( $PROCESS_EXTRA_ARGS )
    process_cmd+=("${extra_args[@]}")
  fi

  "${process_cmd[@]}" 2>&1 | tee "$LOGS_DIR/ns_process_data.log"
}

make_splits() {
  log "Creating 60:20:20 train/validation/test split datasets."
  "$PYTHON_BIN" "$PROJECT_DIR/scripts/make_splits.py" \
    --input "$PROCESSED_DIR" \
    --output-root "$DATA_ROOT" \
    --prefix toy \
    --strategy "$SPLIT_STRATEGY" \
    --train-ratio 0.6 \
    --val-ratio 0.2 \
    --test-ratio 0.2 \
    --manifest-dir "$REPORTS_DIR"
}

latest_config_for() {
  local experiment="$1"
  find "$OUTPUTS_DIR" -type f -name config.yml -path "*$experiment*" -printf '%T@ %p\n' \
    | sort -n \
    | tail -n 1 \
    | cut -d' ' -f2-
}

train_and_eval() {
  local model="$1"
  local split_name="$2"
  local data_dir="$3"
  local experiment="toy_${model}_${split_name}"
  local eval_json="$RESULTS_DIR/${model}_${split_name}_eval.json"
  local render_dir="$RESULTS_DIR/renders/${model}_${split_name}"
  local time_json="$RESULTS_DIR/${model}_${split_name}_time.json"
  local train_log="$LOGS_DIR/${model}_${split_name}.train.log"
  local eval_log="$LOGS_DIR/${model}_${split_name}.eval.log"
  local start_train end_train start_eval end_eval config_path

  [[ -d "$data_dir" ]] || fail "Split dataset not found: $data_dir"

  log "Training $model on $split_name split. Iterations: $ITERATIONS"
  start_train="$(date +%s)"
  ns-train "$model" \
    --vis "$VIS" \
    --max-num-iterations "$ITERATIONS" \
    --experiment-name "$experiment" \
    --output-dir "$OUTPUTS_DIR" \
    nerfstudio-data \
    --data "$data_dir" \
    --eval-mode filename \
    2>&1 | tee "$train_log"
  end_train="$(date +%s)"

  config_path="$(latest_config_for "$experiment")"
  [[ -n "$config_path" && -f "$config_path" ]] || fail "Could not locate config.yml for $experiment"

  log "Evaluating $model on $split_name split."
  mkdir -p "$render_dir"
  start_eval="$(date +%s)"
  ns-eval \
    --load-config "$config_path" \
    --output-path "$eval_json" \
    --render-output-path "$render_dir" \
    2>&1 | tee "$eval_log"
  end_eval="$(date +%s)"

  cat > "$time_json" <<EOF
{
  "model": "$model",
  "split": "$split_name",
  "experiment": "$experiment",
  "config": "$config_path",
  "iterations": $ITERATIONS,
  "train_seconds": $((end_train - start_train)),
  "eval_seconds": $((end_eval - start_eval)),
  "quick_mode": $QUICK
}
EOF
}

summarize() {
  log "Summarizing metrics."
  "$PYTHON_BIN" "$PROJECT_DIR/scripts/summarize_metrics.py" \
    --results-dir "$RESULTS_DIR" \
    --markdown "$REPORTS_DIR/metrics_summary.md" \
    --csv "$REPORTS_DIR/metrics_summary.csv"
}

main() {
  if [[ "$RUN_SETUP" -eq 1 ]]; then
    setup_env
  fi

  check_env
  process_video
  make_splits

  if [[ "$SKIP_TRAIN" -eq 0 ]]; then
    IFS=',' read -r -a model_array <<< "$MODELS"
    for model in "${model_array[@]}"; do
      model="$(echo "$model" | xargs)"
      [[ -n "$model" ]] || continue
      if [[ "$RUN_VALIDATION" -eq 1 ]]; then
        train_and_eval "$model" "val" "$DATA_ROOT/toy_val_dataset"
      fi
      if [[ "$RUN_TEST" -eq 1 ]]; then
        train_and_eval "$model" "test" "$DATA_ROOT/toy_test_dataset"
      fi
    done
  fi

  summarize
  log "Done. Read: $REPORTS_DIR/metrics_summary.md"
}

main "$@"
