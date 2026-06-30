#!/usr/bin/env bash
# ============================================================
# Lab 3 – Audio Signal Processing
# Run all tasks in order.
#
# Usage:
#   cd lab3
#   bash run_lab.sh                   # default settings
#   bash run_lab.sh --snr -10 0 10 20 # custom SNR levels
# ============================================================

set -euo pipefail

# ── Config ──────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Auto-detect Python: prefer local venv, then lab2 venv, then system python3
if   [[ -x ".venv/bin/python" ]];                        then PYTHON=".venv/bin/python"
elif [[ -x "../lab2/.venv/bin/python" ]];                then PYTHON="../lab2/.venv/bin/python"
elif command -v python3 &>/dev/null;                      then PYTHON="python3"
else echo "ERROR: no Python found"; exit 1; fi

echo "Python: $PYTHON  ($(${PYTHON} --version))"

# Parse --snr flag (optional)
SNR_VALUES="-5 0 5 10 15 20 25"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --snr) shift; SNR_VALUES="$*"; break ;;
    *) echo "Unknown flag: $1"; exit 1 ;;
  esac
done

# ── Colour helpers ───────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

header() { echo -e "\n${BOLD}${CYAN}══════════════════════════════════════${RESET}"; \
           echo -e "${BOLD}${CYAN}  $*${RESET}"; \
           echo -e "${BOLD}${CYAN}══════════════════════════════════════${RESET}"; }
ok()     { echo -e "${GREEN}✓ $*${RESET}"; }
warn()   { echo -e "${YELLOW}⚠  $*${RESET}"; }
err()    { echo -e "${RED}✗ $*${RESET}"; }

# ── Dependency check ─────────────────────────────────────────
header "Checking dependencies"
MISSING=()
for pkg in numpy scipy librosa soundfile matplotlib pandas pesq pystoi tqdm; do
  if $PYTHON -c "import $pkg" 2>/dev/null; then
    ok "$pkg"
  else
    err "$pkg  (missing)"
    MISSING+=("$pkg")
  fi
done

if [[ ${#MISSING[@]} -gt 0 ]]; then
  warn "Installing missing packages: ${MISSING[*]}"
  $PYTHON -m pip install --quiet "${MISSING[@]}"
fi

# Optional packages (warn but do not abort)
for pkg in pesq pystoi; do
  $PYTHON -c "import $pkg" 2>/dev/null || warn "$pkg not installed – metric will be skipped"
done

# ── Data sanity checks ───────────────────────────────────────
header "Checking data directories"
for dir in data/music data/voice; do
  count=$(find "$dir" -maxdepth 1 \( -name "*.wav" -o -name "*.mp3" -o -name "*.flac" -o -name "*.ogg" \) 2>/dev/null | wc -l | tr -d ' ')
  if [[ "$count" -eq 0 ]]; then
    err "No audio files in $dir"
    if [[ "$dir" == "data/music" ]]; then
      warn "Tasks 2 & 3 will be skipped."
      SKIP_MUSIC=1
    else
      warn "Tasks 4, 5 & 6 will be skipped."
      SKIP_VOICE=1
    fi
  else
    ok "$dir  ($count file(s) found)"
  fi
done
SKIP_MUSIC=${SKIP_MUSIC:-0}
SKIP_VOICE=${SKIP_VOICE:-0}

# ── Run helper ───────────────────────────────────────────────
run_task() {
  local name="$1"; shift
  header "$name"
  if $PYTHON -m "$@"; then
    ok "$name completed"
  else
    err "$name FAILED (exit $?)"
    return 1
  fi
}

# ── Task 2 – Mel-spectrograms ────────────────────────────────
if [[ $SKIP_MUSIC -eq 0 ]]; then
  run_task "Task 2 – Mel-spectrogram comparison" \
    project.interface.task2_spectrogram \
    --data-dir data/music \
    --output-dir output/figures/task2
else
  warn "Task 2 skipped – no music files"
fi

# ── Task 3 – Spectral features ───────────────────────────────
if [[ $SKIP_MUSIC -eq 0 ]]; then
  run_task "Task 3 – Spectral features" \
    project.interface.task3_features \
    --data-dir data/music \
    --output-dir output/figures/task3
else
  warn "Task 3 skipped – no music files"
fi

# ── Task 4 – Noise mixing ────────────────────────────────────
if [[ $SKIP_VOICE -eq 0 ]]; then
  run_task "Task 4 – Noise mixing" \
    project.interface.task4_noise_mix \
    --voice-dir data/voice \
    --noise-dir data/noise \
    --audio-out output/audio/noisy \
    --fig-out output/figures/task4 \
    --snr-values $SNR_VALUES
else
  warn "Task 4 skipped – no voice files"
fi

# ── Task 5 – Quality metrics ─────────────────────────────────
if [[ $SKIP_VOICE -eq 0 ]]; then
  run_task "Task 5 – Quality metrics comparison" \
    project.interface.task5_metrics \
    --noisy-dir output/audio/noisy \
    --fig-out output/figures/task5 \
    --report-out output/reports \
    --snr-values $SNR_VALUES
else
  warn "Task 5 skipped – no voice files"
fi

# ── Task 6 – DeepFilterNet2 ──────────────────────────────────
if [[ $SKIP_VOICE -eq 0 ]]; then
  if $PYTHON -c "import df" 2>/dev/null; then
    run_task "Task 6 – DeepFilterNet2 enhancement" \
      project.interface.task6_deepfilter \
      --noisy-dir output/audio/noisy \
      --enhanced-dir output/audio/enhanced \
      --fig-out output/figures/task6 \
      --report-out output/reports \
      --snr-values $SNR_VALUES
  else
    warn "Task 6 skipped – deepfilternet not installed"
    warn "  Install with:  $PYTHON -m pip install deepfilternet"
  fi
else
  warn "Task 6 skipped – no voice files"
fi

# ── Summary ──────────────────────────────────────────────────
header "Results"
echo "Figures:"
find output/figures -name "*.png" 2>/dev/null | sort | while read -r f; do
  size=$(du -k "$f" | cut -f1)
  printf "  %-60s %4s KB\n" "$f" "$size"
done

echo ""
echo "Reports:"
find output/reports -name "*.csv" 2>/dev/null | sort | while read -r f; do
  rows=$(tail -n +2 "$f" | wc -l | tr -d ' ')
  printf "  %-60s %4s rows\n" "$f" "$rows"
done

echo ""
ok "All done.  Open output/ to view results."
