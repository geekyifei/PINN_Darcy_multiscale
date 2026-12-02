#!/usr/bin/env bash
#
# Full 128x128 spectral-bias pipeline, end to end.
#
#   ./run_all.sh                    # the production 128x128 run
#   ./run_all.sh --device cuda      # force the Gram onto the GPU
#   ./run_all.sh --grid 32          # small end-to-end rehearsal (~70 min)
#   ./run_all.sh --gd-steps 10000   # shorter stage 4: reaches lam_1 t = 1e3
#   ./run_all.sh --train-device cuda  # stage 4 on an NVIDIA card (float64!)
#   ./run_all.sh --skip-train       # kernel + analysis + figures
#   ./run_all.sh --force            # redo steps whose outputs already exist
#   PYTHON=/path/to/python ./run_all.sh
#
# Stages
#   0  KLE bases                         ~10 s      data/outputs_logT/kle_gamma_*.npz
#   1  ntk_spectral_bias.py              see below  K, its spectrum, the
#                                                   numerical rank, k_res, E_i
#   2  ntk_gamma_mse_vs_time.py          ~1 min     R_gamma(t), T(gamma,delta)
#   3  report_tables.py                  instant    markdown tables
#   4  ntk_train_vs_bound.py             ~18 h      trained network vs theory
#      (--train-device cuda for one process on a CUDA card)
#   5  fig01_spectral_bias_panels.py     seconds    the two draft figures (draft Figures_plotting_scripts)
#
# Stage 4 is by far the longest and is the only optional one: stages 1-3 are
# the analysis, stage 4 is its experimental validation.  Every stage is
# resumable -- a stage whose outputs already exist is skipped unless --force is
# given -- so an interrupted run can simply be restarted.
#
# GPU.  Stage 1 and stage 4 both accept --device auto|cpu|cuda|cuda:N.
# Stage 1 uses it only for the Gram accumulation, which is N^2 P = 2.7e14
# float64 flops at 128x128 and is the whole cost of that stage.  Everything
# downstream is O(N^2) or better and stays on the CPU, including the 16384^2
# eigendecomposition, which LAPACK does better than cuSOLVER at the 1/64
# float64 rate of a consumer card.  Stage 4 runs as five CPU shards by default;
# --train-device cuda runs one process over the gammas in sequence.  float64 is
# required, so a datacenter card is usually needed for a speedup.
#
#   stage 1, 128x128, float64:   ~55 min CPU (14 cores)   ~10-20 min on a
#                                4090-class card, plus ~5 min for the eigh
#
# Device memory at 128x128: 2.1 GB for the Gram, plus --jac-mem GB for the
# Jacobian block, plus autodiff working space.  The 4 GB default therefore
# wants ~8 GB free; drop --jac-mem to 2 on a smaller card (it only changes the
# chunk count, never the result).
#
# WINDOWS.  Run under Git Bash or MSYS2, not PowerShell or cmd.  Everything
# below is portable: no macOS-only utilities, and every path handed to Python
# is relative to a directory this script has already cd'd into, so MSYS never
# has to translate one.  Two things to check on a fresh Windows box:
#   * the file must keep LF line endings.  If git checked it out as CRLF, bash
#     fails with "$'\r': command not found"; fix with
#         git config core.autocrlf input   (then re-checkout), or
#         sed -i 's/\r$//' run_all.sh
#   * `pip install torch` gives a CPU-only wheel.  The preflight below prints
#     whether CUDA is actually visible -- read it before walking away.
#
# PORTABILITY.  The only other things to check are (a) PYTHON points at an
# interpreter with torch >= 2.0, and (b) JOBS/THREADS suit the core count: the
# product JOBS*THREADS should be at most the number of physical cores.

set -euo pipefail

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

GRID=128
GAMMAS=(0.5 0.2 0.1 0.05 0.02)
DEVICE=auto                # auto | cpu | cuda   (stage 1 Gram only)
JAC_MEM=4.0                # GB per Jacobian block; device memory when on GPU
SKIP_TRAIN=0
FORCE=0
TRAIN_DEVICE=cpu           # cpu | cuda | cuda:N   (stage 4 only)
GD_STEPS=50000
GD_SAFETY=0.1

# Conda environment to look for, if PYTHON is not set in the environment.
ENV_NAME="${ENV_NAME:-torch_mac_py_310}"

detect_cores() {
    if command -v nproc >/dev/null 2>&1; then
        nproc
    elif [ -n "${NUMBER_OF_PROCESSORS:-}" ]; then     # Windows
        echo "$NUMBER_OF_PROCESSORS"
    elif getconf _NPROCESSORS_ONLN >/dev/null 2>&1; then
        getconf _NPROCESSORS_ONLN
    elif command -v sysctl >/dev/null 2>&1; then      # macOS
        sysctl -n hw.ncpu
    else
        echo 8
    fi
}

# Parallel training shards, and threads per shard.  JOBS*THREADS <= cores.
NCORES="$(detect_cores)"
JOBS=5
THREADS=$(( NCORES / JOBS )); [ "$THREADS" -lt 1 ] && THREADS=1

# Threads for the single-process stages (kernel + eigendecomposition).
#
# This MUST be set explicitly.  torch and scipy each load their own OpenMP
# runtime; with neither capped they oversubscribe and LAPACK collapses -- a
# 1024x1024 eigh measured 0.13 s capped and over 100 s uncapped.  At 16384x16384
# that is the difference between minutes and never finishing, and the failure is
# silent: the run just appears to hang.
SOLO_THREADS="$NCORES"

while [ $# -gt 0 ]; do
    case "$1" in
        --grid)        GRID="$2"; shift 2 ;;
        --gammas)      shift; GAMMAS=(); while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do GAMMAS+=("$1"); shift; done ;;
        --device)      DEVICE="$2"; shift 2 ;;
        --jac-mem)     JAC_MEM="$2"; shift 2 ;;
        --skip-train)  SKIP_TRAIN=1; shift ;;
        --train-device) TRAIN_DEVICE="$2"; shift 2 ;;
        --force)       FORCE=1; shift ;;
        --jobs)        JOBS="$2"; THREADS=$(( NCORES / JOBS )); [ "$THREADS" -lt 1 ] && THREADS=1; shift 2 ;;
        --threads)     THREADS="$2"; shift 2 ;;
        --gd-steps)    GD_STEPS="$2"; shift 2 ;;
        --gd-safety)   GD_SAFETY="$2"; shift 2 ;;
        # Print the header block: everything from line 2 up to `set -e`.
        -h|--help)     sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" \
                           | sed '$d'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

# --------------------------------------------------------------------------
# Interpreter
# --------------------------------------------------------------------------
#
# Candidates are *tested*, not just probed for existence: an interpreter
# without torch.func is useless here and the failure is otherwise deferred to
# the middle of stage 1.  Windows conda puts python.exe at the env root rather
# than in bin/, so both layouts are tried.

usable_python() {
    [ -n "$1" ] && [ -x "$1" ] && "$1" -c \
        "import numpy, scipy, matplotlib; from torch.func import jacrev"         >/dev/null 2>&1
}

if [ -n "${PYTHON:-}" ]; then
    usable_python "$PYTHON" || {
        echo "PYTHON=$PYTHON lacks torch.func (needs torch >= 2.0)" >&2; exit 1; }
else
    for cand in \
        "$HOME/anaconda3/envs/$ENV_NAME/bin/python" \
        "$HOME/miniforge3/envs/$ENV_NAME/bin/python" \
        "$HOME/miniconda3/envs/$ENV_NAME/bin/python" \
        "$HOME/anaconda3/envs/$ENV_NAME/python.exe" \
        "$HOME/miniforge3/envs/$ENV_NAME/python.exe" \
        "$HOME/miniconda3/envs/$ENV_NAME/python.exe" \
        /usr/bin/python3 \
        "$(command -v python3 || true)" \
        "$(command -v python || true)"
    do
        usable_python "$cand" && PYTHON="$cand" && break
    done
fi
[ -n "${PYTHON:-}" ] || { echo "
No interpreter with torch.func (torch >= 2.0) found.  Re-run as:
    PYTHON=/path/to/python ./run_all.sh
or point ENV_NAME at the right conda environment." >&2; exit 1; }

# Preflight: what torch is this, and is the GPU actually visible?  A CPU-only
# wheel is the single most common Windows surprise, and --device auto would
# silently fall back to the CPU for an hour without saying so here.
PREFLIGHT="$("$PYTHON" - "$DEVICE" <<'EOF'
import sys, torch
want = sys.argv[1]
ok = torch.cuda.is_available()
line = f"torch {torch.__version__}, cuda available: {ok}"
if ok:
    p = torch.cuda.get_device_properties(0)
    line += f" -- {p.name}, {p.total_memory / 1024**3:.1f} GB"
elif want == "cuda":
    print("  --device cuda requested but torch reports no CUDA device.",
          file=sys.stderr)
    sys.exit(1)
print(line)
EOF
)" || { echo "
Install a CUDA build of torch, or run with --device cpu." >&2; exit 1; }

LOGDIR="$HERE/logs"
mkdir -p "$LOGDIR"
RESULTS="$HERE/results"
FIGURES="$HERE/figures"

# Run from HERE and pass bare script names.  Absolute MSYS paths (/c/Users/...)
# are not understood by a native Windows Python, and MSYS's automatic argument
# translation is unreliable; staying relative sidesteps the whole problem.
cd "$HERE"

echo "=================================================================="
echo "spectral-bias pipeline"
# Reach of the training stage; awk because bash has no float arithmetic.
REACH="$(awk "BEGIN{printf \"%.3g\", $GD_SAFETY * $GD_STEPS}")"

echo "  repo        : $REPO"
echo "  python      : $PYTHON"
echo "  $PREFLIGHT"
echo "  grid        : ${GRID}x${GRID}"
echo "  gammas      : ${GAMMAS[*]}"
echo "  stage 1     : device=$DEVICE, ${JAC_MEM} GB per Jacobian block"
echo "  stage 4     : device=$TRAIN_DEVICE"
echo "  cores       : $NCORES  (solo stages $SOLO_THREADS thr; "\
"train $JOBS jobs x $THREADS thr)"
echo "  train stage : $([ "$SKIP_TRAIN" = 1 ] && echo skipped || \
echo "$GD_STEPS GD steps per gamma at safety $GD_SAFETY, reaching lam_1 t = $REACH")"
echo "  logs        : $LOGDIR"
echo "=================================================================="

started=$(date +%s)
stage_start() { echo; echo "--- [$1] $2"; STAGE_T0=$(date +%s); }
stage_done()  { echo "--- [$1] done in $(( $(date +%s) - STAGE_T0 ))s"; }
have() { [ "$FORCE" = 0 ] && [ -e "$1" ]; }

# --------------------------------------------------------------------------
# 0. KLE ensembles
# --------------------------------------------------------------------------

stage_start 0 "KLE bases"
if have "$REPO/data/outputs_logT/kle_gamma_0.02.npz"; then
    echo "    present, skipping (use --force to rebuild)"
else
    ( cd "$REPO" && "$PYTHON" data/kle_lognormal_gaussian_separable.py --ensemble ) \
        2>&1 | tee "$LOGDIR/stage0_kle.log" | tail -3
fi
stage_done 0

# --------------------------------------------------------------------------
# 1. Kernel, exact Fourier response, exact covariance projection
# --------------------------------------------------------------------------

NPZ="$RESULTS/ntk_spectral_bias_${GRID}.npz"
stage_start 1 "empirical NTK + exact projections  (the long single-process stage)"
if have "$NPZ" && "$PYTHON" -c "
import numpy as np, sys
sys.exit(0 if 'ntk_Q_lead' in np.load(r'$NPZ').files else 1)" 2>/dev/null; then
    echo "    $NPZ is current, skipping"
else
    OMP_NUM_THREADS=$SOLO_THREADS OPENBLAS_NUM_THREADS=$SOLO_THREADS \
    MKL_NUM_THREADS=$SOLO_THREADS VECLIB_MAXIMUM_THREADS=$SOLO_THREADS \
    NUMEXPR_NUM_THREADS=$SOLO_THREADS \
    "$PYTHON" ntk_spectral_bias.py --ntk-grid "$GRID" \
        --gammas "${GAMMAS[@]}" --device "$DEVICE" --jac-mem-gb "$JAC_MEM" \
        2>&1 | tee "$LOGDIR/stage1_ntk_${GRID}.log"
fi
stage_done 1

# --------------------------------------------------------------------------
# 2. Residual curves and decay times
# --------------------------------------------------------------------------

stage_start 2 "R_gamma(t) and T(gamma, delta)"
OMP_NUM_THREADS=$SOLO_THREADS \
"$PYTHON" ntk_gamma_mse_vs_time.py --grid "$GRID" \
    --gammas "${GAMMAS[@]}" 2>&1 | tee "$LOGDIR/stage2_mse_time_${GRID}.log"
stage_done 2

# --------------------------------------------------------------------------
# 3. Report tables
# --------------------------------------------------------------------------

stage_start 3 "markdown tables for the report"
"$PYTHON" report_tables.py --grid "$GRID" > "$LOGDIR/stage3_tables_${GRID}.log"
echo "    wrote $LOGDIR/stage3_tables_${GRID}.log"
stage_done 3

# --------------------------------------------------------------------------
# 4. Train the real network against the prediction
# --------------------------------------------------------------------------

if [ "$SKIP_TRAIN" = 1 ]; then
    echo; echo "--- [4] training stage skipped (--skip-train)"
elif [ "$TRAIN_DEVICE" != cpu ]; then
    # One process walking the gammas in sequence: they would contend for the
    # one card.  float64 is required; a datacenter card is usually needed.
    stage_start 4 "training on $TRAIN_DEVICE, gammas in sequence"
    "$PYTHON" ntk_train_vs_bound.py \
        --grid "$GRID" --gammas "${GAMMAS[@]}" \
        --gd-steps "$GD_STEPS" --gd-eta-safety "$GD_SAFETY" \
        --device "$TRAIN_DEVICE" \
        2>&1 | tee "$LOGDIR/stage4_train_${TRAIN_DEVICE//:/_}.log" | tail -40
    stage_done 4
else
    stage_start 4 "training $JOBS gammas concurrently on the CPU"
    pids=()
    for g in "${GAMMAS[@]}"; do
        # Each shard writes its own result file, train_vs_bound_<grid>_g<gamma>.json.
        "$PYTHON" ntk_train_vs_bound.py \
            --grid "$GRID" --gammas "$g" --tag "_g$g" \
            --gd-steps "$GD_STEPS" --gd-eta-safety "$GD_SAFETY" \
            --device cpu --threads "$THREADS" \
            > "$LOGDIR/stage4_train_g${g}.log" 2>&1 &
        # Note: no ${pids[-1]} here -- macOS ships bash 3.2, which does not
        # support negative array subscripts.
        last=$!
        pids+=($last)
        echo "    gamma=$g  pid $last  -> $LOGDIR/stage4_train_g${g}.log"
    done
    fail=0
    for p in "${pids[@]}"; do wait "$p" || fail=1; done
    [ "$fail" = 0 ] || echo "    WARNING: at least one shard failed; see the logs"
    grep -h "final MSE" "$LOGDIR"/stage4_train_g*.log || true
    stage_done 4
fi

stage_start 5 "draft figures"
"$PYTHON" "$REPO/draft_pinn_with_Fourier_Scaling/Figures_plotting_scripts/fig01_spectral_bias_panels.py" \
    --results "$RESULTS" --out "$FIGURES"
stage_done 5

# --------------------------------------------------------------------------

echo
echo "=================================================================="
echo "pipeline finished in $(( ($(date +%s) - started) / 60 )) min"
echo "  figures : $FIGURES"
ls -1 "$FIGURES"/fig2a_lnK_radial_spectrum_vs_cumulative_energy.png \
      "$FIGURES"/fig2b_normalized_MSE_vs_time_ntk.png 2>/dev/null | sed 's/^/            /'
echo "  results : $RESULTS"
echo "=================================================================="
