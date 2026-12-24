#!/usr/bin/env zsh
#
# A convenience helper written for Perlmutter (NERSC). On any other system it will
# probably need changes: see "Written for Perlmutter" in `scripts/README.md`.
#SBATCH -qshared
#SBATCH -Cgpu
#SBATCH -N1
#SBATCH -n1
#SBATCH -G1
#SBATCH -c32

# The OmniFold half alone measured ~41 minutes for the shipped configuration
# (1.6M samples, 12 jet observables, 3 iterations, 50 epochs). The redraw
# and report on top are a few minutes. 75 is ~1.5x the whole pipeline
# and still well inside what `shared` backfills.
#SBATCH -t01:15:00

#SBATCH -Jdeconvolve_omnifold
#SBATCH -oslurm-%j.log

# OmniFold against an existing run directory.
#
#     sbatch scripts/submit_omnifold.zsh runs/2026-09-06T203848Z
#
# The run directory is read for its `config.json` and written for the OmniFold
# artifacts; the Deconvolve training in it is neither repeated nor disturbed.
# `submit.zsh` runs OmniFold as one of its own steps; this is for a run made
# without it, or for rerunning the baseline with different flags.
#
# The worker's uv environment must already be resolved. It is not in `uv.lock` --
# it is a PEP 723 script -- so first use downloads ~3.5GB of CUDA wheels, which a
# compute node usually cannot do. Warm it on a login node first:
#
#     uv run --no-project --locked src/deconvolve/baselines/_omnifold_worker.py
#
# No CUDA module is needed, because those wheels are TensorFlow's own CUDA 12
# libraries. If TensorFlow finds no GPU it runs on the CPU without raising --
# correct weights, tens of times slower. The package warns when that happens;
# watch for it in the log.

set -euo pipefail

RUN_DIR="${1:?usage: sbatch scripts/submit_omnifold.zsh <run_dir>}"

PROJECT_DIR=/global/u1/k/kdesai/deconvolve
cd "${PROJECT_DIR}"

if [[ ! -f "${RUN_DIR}/config.json" ]]; then
  print -u2 "No config.json in ${RUN_DIR} -- that is not a run directory."
  exit 1
fi

echo "DECONVOLVE_CACHE_DIR = ${DECONVOLVE_CACHE_DIR:-<unset: using ./.cache>}"
echo "Run dir: ${RUN_DIR}"

export DECONVOLVE_TIMING=1

# `module` is a shell function that only a login shell has; see the comment in
# `scripts/_lmod.zsh`. Sourced after the cheap argument checks, so they still fail
# fast on a machine without Lmod, but before the unfolding, so a broken module
# system does not surface only after it.
source "${PROJECT_DIR}/scripts/_lmod.zsh"

uv run deconvolve baseline omnifold "${RUN_DIR}" "${@:2}"

# Redraws the figures with the OmniFold curve on them, then recompiles the PDF.
# Both need LaTeX: the figures are typeset by it too (`text.usetex`).
module load texlive
uv run deconvolve report "${RUN_DIR}"

echo "Artifacts in ${RUN_DIR}:"
ls -1 "${RUN_DIR}"
