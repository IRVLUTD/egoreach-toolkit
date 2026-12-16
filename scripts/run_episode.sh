#!/usr/bin/env bash
# Run the pose-annotation steps 01-08 on one episode, each in its own environment.
#
# usage: scripts/run_episode.sh EPISODE [--no-preview] [--limit N]
#   EPISODE       episode directory (docs/episode_format.md)
#   --no-preview  skip the optional preview rendering (step 08)
#   --limit N     only the first N frames (steps 01-04; the later steps follow), for a quick test
#
# environment variables:
#   VENV_ROOT  environment directory, relative to the caller (default: <repo>/.venvs)
#
# Each step reads the earlier outputs from EPISODE and writes its own there; the script stops at the first failure.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

say() { echo; echo "=== [$1] $2"; }
die() { echo "error: $*" >&2; exit 1; }

episode=""
preview=1
limit=()
while (( $# )); do
  case $1 in
    --no-preview) preview=0 ;;
    --limit) [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || die "--limit needs a positive frame count"; limit=(--limit "$2"); shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    -*) die "unknown option '$1' (see --help)" ;;
    *) [[ -z $episode ]] || die "expected one episode directory"; episode=$1 ;;
  esac
  shift
done
[[ -n $episode ]] || die "usage: scripts/run_episode.sh EPISODE [--no-preview] [--limit N]"
[[ -d $episode ]] || die "no episode directory '$episode'"
VENV_ROOT=${VENV_ROOT:-$REPO/.venvs}
[[ $VENV_ROOT == /* ]] || VENV_ROOT="$PWD/$VENV_ROOT"

# environment, script, whether --limit applies
steps=(
  "fast-foundationstereo 01_ffs_stereo_depth 1"
  "droid-w 02_droidw_camera_pose 1"
  "wilor 03_wilor_hand_detection 1"
  "wilor 04_wilor_hand_pose 1"
  "wilor 05_hand_tracks 0"
  "wilor 06_mano_stereo_fit 0"
  "wilor 07_mano_world_temporal 0"
)
(( preview )) && steps+=("wilor 08_pose_teaser_rendering 0")

for s in "${steps[@]}"; do
  read -r env _ _ <<<"$s"
  [[ -x $VENV_ROOT/$env/bin/python ]] || die "no $env environment in $VENV_ROOT: run scripts/setup_envs.sh $env"
done

start=$SECONDS
for s in "${steps[@]}"; do
  read -r env script lim <<<"$s"
  args=("$episode")
  (( lim )) && args+=(${limit[@]+"${limit[@]}"})
  say "$script" "${VENV_ROOT##*/}/$env"
  "$VENV_ROOT/$env/bin/python" "$REPO/pose_annotation/$script.py" "${args[@]}"
done
echo
echo "done in $(( (SECONDS - start) / 60 )) min: final hand poses in $episode/hand_pose.npz"
