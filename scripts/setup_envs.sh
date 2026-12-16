#!/usr/bin/env bash
# Build the uv environments for pose annotation from requirements/<module>/.
#
# usage: scripts/setup_envs.sh [--fresh] [MODULE ...]
#   MODULE    fast-foundationstereo | wilor | droid-w (default: all three)
#   --fresh   delete the module's environment first (and, for droid-w, its CUDA build directories)
#
# environment variables:
#   VENV_ROOT  environment directory, relative to the caller (default: <repo>/.venvs)
#   CUDA_HOME  CUDA 12.x toolkit used to compile DROID-W's extensions (default: the nvcc on PATH,
#              else /usr/local/cuda)
#   MAX_JOBS   parallel compile jobs for those extensions (default: min(CPU count, 8))
#
# Existing environments are updated in place. See INSTALL.md for checkpoints and MANO models.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ALL_MODULES=(fast-foundationstereo wilor droid-w)
CHUMPY="chumpy @ git+https://github.com/mattloper/chumpy@580566eafc9ac68b2614b64d6f7aaa84eebb70da"
NVDIFFRAST="nvdiffrast==0.4.0+253ac4fpt2.11.0cu128"  # prebuilt for torch 2.11 + CUDA 12.8 (step 08's renderer)
NVDIFFRAST_WHEELS=https://miropsota.github.io/torch_packages_builder/nvdiffrast/

declare -A SUBMODULE=([fast-foundationstereo]=modules/Fast-FoundationStereo [wilor]=modules/WiLoR [droid-w]=modules/DROID-W)
PYTHON_VERSION=3.12

say() { echo; echo "=== [$1] $2"; }
die() { echo "error: $*" >&2; exit 1; }

fresh=0
modules=()
for arg in "$@"; do
  case $arg in
    --fresh) fresh=1 ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) [[ -n ${SUBMODULE[$arg]+x} ]] || die "unknown module '$arg' (choose from: ${ALL_MODULES[*]})"; modules+=("$arg") ;;
  esac
done
(( ${#modules[@]} )) || modules=("${ALL_MODULES[@]}")

command -v uv >/dev/null || die "uv not found; install it: curl -LsSf https://astral.sh/uv/install.sh | sh"
command -v git >/dev/null || die "git not found"
VENV_ROOT=${VENV_ROOT:-$REPO/.venvs}
[[ $VENV_ROOT == /* ]] || VENV_ROOT="$PWD/$VENV_ROOT"

find_cuda() {  # sets CUDA_HOME to a CUDA 12.x toolkit, or dies
  if [[ -z ${CUDA_HOME:-} ]]; then
    if command -v nvcc >/dev/null; then CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
    else CUDA_HOME=/usr/local/cuda; fi
  fi
  [[ -x $CUDA_HOME/bin/nvcc ]] || die "no nvcc in $CUDA_HOME/bin: DROID-W needs a CUDA 12.x toolkit (set CUDA_HOME)"
  local v
  v=$("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9][0-9.]*\),.*/\1/p')
  [[ $v == 12.* ]] || die "DROID-W is built against torch 2.5.1 + CUDA 12.4: needs a CUDA 12.x toolkit, found $v in $CUDA_HOME"
  export CUDA_HOME PATH=$CUDA_HOME/bin:$PATH
  echo "CUDA toolkit: $CUDA_HOME (nvcc $v)"
}

check_env() {  # import what EgoREACH uses from the module, from inside its directory
  local m=$1 py=$2 code
  case $m in
    fast-foundationstereo) code="import core.foundation_stereo, core.utils.utils" ;;
    wilor)                 code="import chumpy, smplx, skimage, wilor.models, ultralytics, dill, nvdiffrast.torch
sys.path.insert(0, sys.argv[1])
import manotorch.manolayer" ;;
    droid-w)               code="import lietorch, droid_backends, torch_scatter, src.frontend, src.backend, src.motion_filter, src.depth_video" ;;
  esac
  (cd "$REPO/${SUBMODULE[$m]}" && "$py" -c "
import sys
sys.path.insert(0, '.')
import torch
$code
print(f'imports OK: python {sys.version.split()[0]}, torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')
" "$REPO/modules/manotorch")
}

setup_module() {
  local m=$1 dir=${SUBMODULE[$1]}
  local venv=$VENV_ROOT/$m
  local py=$venv/bin/python

  say "$m" "submodule $dir"
  git -C "$REPO" submodule update --init "$dir"
  if [[ $m == droid-w ]]; then
    # Fetch only the nested submodule needed for tracking.
    git -C "$REPO/$dir" submodule update --init --recursive thirdparty/lietorch
  fi
  if [[ $m == wilor ]]; then
    git -C "$REPO" submodule update --init modules/manotorch
  fi

  if (( fresh )); then
    if [[ -d $venv ]]; then
      say "$m" "--fresh: removing $venv"
      rm -rf -- "$venv"
    fi
    if [[ $m == droid-w ]]; then
      rm -rf -- "$REPO/$dir/build" "$REPO/$dir/thirdparty/lietorch/build"
    fi
  fi
  if [[ ! -x $py ]]; then
    say "$m" "create environment $venv (Python $PYTHON_VERSION)"
    uv venv "$venv" --python "$PYTHON_VERSION"
  fi

  say "$m" "torch ($(grep -m1 '^torch==' "$REPO/requirements/$m/torch.txt"))"
  uv pip install --python "$py" -r "$REPO/requirements/$m/torch.txt"
  say "$m" "requirements"
  local excludes=()
  [[ -f $REPO/requirements/$m/excludes.txt ]] && excludes=(--excludes "$REPO/requirements/$m/excludes.txt")
  uv pip install --python "$py" -r "$REPO/requirements/$m/requirements.txt" "${excludes[@]}"

  case $m in
    wilor)
      say "$m" "chumpy (reads MANO .pkl files; its setup.py needs pip and setuptools, so no build isolation)"
      uv pip install --python "$py" pip setuptools wheel
      uv pip install --python "$py" --no-build-isolation "$CHUMPY"
      say "$m" "nvdiffrast (renders step 08's video)"
      uv pip install --python "$py" --no-deps --no-index --find-links "$NVDIFFRAST_WHEELS" "$NVDIFFRAST"
      ;;
    droid-w)
      if "$py" -c "import lietorch, droid_backends" 2>/dev/null; then
        say "$m" "lietorch and droid_backends already installed (use --fresh to rebuild)"
      else
        find_cuda
        local cpus; cpus=$(nproc)
        export MAX_JOBS=${MAX_JOBS:-$(( cpus < 8 ? cpus : 8 ))}
        say "$m" "compile lietorch (about 10 min)"
        uv pip install --python "$py" --no-build-isolation --refresh-package lietorch --reinstall-package lietorch "$REPO/$dir/thirdparty/lietorch"
        say "$m" "compile droid_backends (about 5 min)"
        uv pip install --python "$py" --no-build-isolation --refresh-package droid-backends --reinstall-package droid-backends "$REPO/$dir"
      fi
      ;;
  esac

  say "$m" "check"
  check_env "$m" "$py"
}

report_weights() {
  local f
  say "checkpoints" "files the modules load (download them as each module's README says)"
  for f in \
    modules/Fast-FoundationStereo/weights/23-36-37/model_best_bp2_serialize.pth \
    modules/Fast-FoundationStereo/weights/23-36-37/cfg.yaml \
    modules/WiLoR/pretrained_models/wilor_final.ckpt \
    modules/WiLoR/pretrained_models/detector.pt \
    modules/WiLoR/mano_data/MANO_RIGHT.pkl \
    modules/manotorch/assets/mano/models/MANO_RIGHT.pkl \
    modules/manotorch/assets/mano/models/MANO_LEFT.pkl \
    modules/DROID-W/pretrained/droid.pth; do
    if [[ -s $REPO/$f ]]; then printf '  found    %s\n' "$f"; else printf '  MISSING  %s\n' "$f"; fi
  done
  echo "  WiLoR uses MANO_RIGHT.pkl. manotorch uses both MANO files."
}

for m in "${modules[@]}"; do setup_module "$m"; done
report_weights
echo
echo "Done: ${modules[*]} in $VENV_ROOT"
