#!/usr/bin/env bash
# Shared environment selection for the Reddit Bash launchers.
initialize_reddit_runtime() {
  if [[ -z "${PYTHON_BIN:-}" ]]; then
    local prefix="${CONDA_PREFIX:-}"
    prefix="${prefix//\\//}"
    if [[ "${prefix##*/}" == reddit-gpt2 ]]; then
      if [[ -f "$prefix/python.exe" ]]; then
        PYTHON_BIN="$prefix/python.exe"
      else
        PYTHON_BIN="$prefix/bin/python"
      fi
    else
      local conda_bin bootstrap
      conda_bin="$(command -v conda || command -v conda.exe || true)"
      bootstrap="$(command -v python || command -v python3 || true)"
      if [[ -z "$conda_bin" || -z "$bootstrap" ]]; then
        echo 'Set PYTHON_BIN to the reddit-gpt2 environment Python executable.' >&2
        return 1
      fi
      PYTHON_BIN="$("$conda_bin" env list --json | "$bootstrap" -c '
import json, os, sys
for prefix in json.load(sys.stdin)["envs"]:
    prefix = prefix.replace(chr(92), "/").rstrip("/")
    if prefix.rsplit("/", 1)[-1] == "reddit-gpt2":
        print(prefix + ("/python.exe" if os.name == "nt" else "/bin/python"))
        break
else:
    raise SystemExit("reddit-gpt2 not found; set PYTHON_BIN explicitly")
')"
      PYTHON_BIN="${PYTHON_BIN%$'\r'}"
    fi
  fi
  if command -v cygpath >/dev/null 2>&1 && [[ "$PYTHON_BIN" == *[\\/:]* ]]; then
    PYTHON_BIN="$(cygpath -u "$PYTHON_BIN")"
  fi
  command -v "$PYTHON_BIN" >/dev/null
  export PYTHONNOUSERSITE=1 PYTHONIOENCODING=utf-8
  if [[ -z "${HF_HOME:-}" && -d "$ROOT_DIR/../imdb/.hf_cache" ]]; then
    HF_HOME="$(cd "$ROOT_DIR/../imdb/.hf_cache" && pwd)"
    if command -v cygpath >/dev/null 2>&1; then HF_HOME="$(cygpath -w "$HF_HOME")"; fi
    export HF_HOME
  fi
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  echo "Python: $PYTHON_BIN (user site-packages disabled)"
}

require_adapter_checkpoint() {
  [[ -f "$1/adapter_config.json" && -f "$1/tokenizer_config.json" ]] &&
    [[ -f "$1/adapter_model.safetensors" || -f "$1/adapter_model.bin" ]]
}

require_empty_destination() {
  if [[ -e "$1" ]]; then
    if [[ ! -d "$1" ]] || [[ -n "$(find "$1" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
      echo "Output already exists: $1. Choose a new output directory." >&2
      return 1
    fi
  fi
}

configure_reddit_model() {
  MODEL_SIZE="${MODEL_SIZE:-gpt2-medium}"
  case "$MODEL_SIZE" in
    gpt2)
      SFT_DIR="${SFT_DIR:-checkpoints/sft}"
      REWARD_MODEL_PATH="${REWARD_MODEL_PATH:-checkpoints/reward}"
      ;;
    gpt2-medium)
      SFT_DIR="${SFT_DIR:-checkpoints/gpt2_medium_sft}"
      REWARD_MODEL_PATH="${REWARD_MODEL_PATH:-checkpoints/gpt2_medium_reward}"
      ;;
    gpt2-large)
      SFT_DIR="${SFT_DIR:-checkpoints/gpt2_large_sft}"
      REWARD_MODEL_PATH="${REWARD_MODEL_PATH:-checkpoints/gpt2_large_reward}"
      ;;
    *) echo 'MODEL_SIZE must be gpt2, gpt2-medium, or gpt2-large.' >&2; return 1 ;;
  esac
  BASE_MODEL="${BASE_MODEL:-$MODEL_SIZE}"
  MODEL_TAG="${MODEL_SIZE//-/_}"
  MODEL_PREFIX="${MODEL_PREFIX:-${MODEL_TAG}_dprankgrpo}"
}

require_matching_base_model() {
  "$PYTHON_BIN" -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    actual = json.load(stream).get("base_model_name_or_path", "")
if actual.replace(chr(92), "/").rstrip("/").rsplit("/", 1)[-1] != sys.argv[2]:
    raise SystemExit(f"Wrong base model in {sys.argv[1]}: {actual}; expected {sys.argv[2]}")
' "$1/adapter_config.json" "$MODEL_SIZE"
}
