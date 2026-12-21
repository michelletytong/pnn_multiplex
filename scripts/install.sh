#!/usr/bin/env bash
# Install what scripts/check_requirements.sh finds missing, and nothing else.
#
#   bash scripts/install.sh --dry-run   # list what would be installed; change nothing
#   bash scripts/install.sh             # list it, ask, then install
#   bash scripts/install.sh --yes       # skip the question (for CI)
#   bash scripts/install.sh --no-pnn    # skip the PNN detector (env cpn, its repo, weights)
#
# Package versions are NOT written here: pip installs from environment/requirements-*.txt.
# Safe to re-run. Never uses sudo, never pipes a download into a shell. Anything it cannot
# do safely is printed as a manual step.
set -u

# ---- settings (same minimums as check_requirements.sh) ----------------------------------
ENVS="pnn-analysis|3.11|requirements-analysis.txt pnn-seg|3.11|requirements-seg.txt cpn|3.8|requirements-cpn.txt"
CPN_URL="https://github.com/ciampluca/counting_perineuronal_nets"
CPN_TAG="v0.5"        # repo tag that matches the weights below
WEIGHTS_URL="https://github.com/ciampluca/counting_perineuronal_nets/releases/download/v0.5/pnn_v2_fasterrcnn_640.zip"
# -----------------------------------------------------------------------------------------

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DRY=0; YES=0; PNN=1
for arg in "$@"; do case "$arg" in
  --dry-run) DRY=1;; --yes|-y) YES=1;; --no-pnn) PNN=0;;
  -h|--help) sed -n 2,12p "$0"; exit 0;;
  *) echo "unknown option: $arg" >&2; exit 2;; esac; done

cfg_value() { sed -nE "s/^[[:space:]]*$1:[[:space:]]*([^ #]+).*/\1/p" "$ROOT/config.yaml" | head -1; }
abspath() { case "$1" in /*) echo "$1";; *) echo "$ROOT/$1";; esac; }
PLAN=(); MANUAL=()          # PLAN entries are "label|command words..."
OS="$(uname -s)"

# ---- 1. system tools ---------------------------------------------------------------------
need_tool() {  # need_tool <tool> <brew formula or empty> <manual hint>
  command -v "$1" >/dev/null 2>&1 && return 0
  if [ "$OS" = Darwin ] && command -v brew >/dev/null 2>&1 && [ -n "$2" ]; then
    PLAN+=("install $1 (Homebrew)|brew install $2")
  else MANUAL+=("$1 is missing. $3"); fi
}
need_tool git "git" "Install it with your package manager (e.g. 'sudo apt install git' — run it yourself)."
need_tool make "make" "Install it with your package manager (e.g. 'sudo apt install make')."
HAVE_CONDA=1
if ! command -v conda >/dev/null 2>&1; then
  HAVE_CONDA=0
  if [ "$OS" = Darwin ] && command -v brew >/dev/null 2>&1; then PLAN+=("install Miniconda (Homebrew)|brew install --cask miniconda")
  else MANUAL+=("conda is missing. Install Miniconda from https://docs.conda.io/en/latest/miniconda.html, then OPEN A NEW TERMINAL."); fi
fi

# ---- 2. environments -----------------------------------------------------------------------
if [ "$HAVE_CONDA" -eq 1 ]; then
  for spec in $ENVS; do
    name="${spec%%|*}"; rest="${spec#*|}"; pyver="${rest%%|*}"; req="$ROOT/environment/${rest#*|}"
    [ "$PNN" -eq 0 ] && [ "$name" = cpn ] && continue
    if ! conda env list 2>/dev/null | awk '{print $1}' | grep -qx "$name"; then
      PLAN+=("create env $name (python $pyver) and install its pinned packages|conda create -y -n $name python=$pyver pip")
      PLAN+=("pip install pinned packages into $name|conda run --no-capture-output -n $name python -m pip install -r $req")
      continue
    fi
    if ! conda run -n "$name" python -I "$ROOT/scripts/_check_packages.py" "$req" >/dev/null 2>&1; then
      PLAN+=("fix packages in existing env $name|conda run --no-capture-output -n $name python -m pip install -r $req")
    fi
  done
else
  MANUAL+=("After conda is installed, re-run this script to create the three environments.")
fi

# ---- 3. PNN detector repo + weights (the external code we depend on) ------------------------
if [ "$PNN" -eq 1 ]; then
  REPO="$(abspath "$(cfg_value cpn_repo)")"; MODEL="$(abspath "$(cfg_value pnn_model)")"
  if [ ! -f "$REPO/predict.py" ]; then
    if command -v git >/dev/null 2>&1; then PLAN+=("clone the PNN detector repo at $CPN_TAG into $REPO|git clone --branch $CPN_TAG $CPN_URL $REPO")
    else MANUAL+=("Clone $CPN_URL (tag $CPN_TAG) into $REPO once git is installed."); fi
  fi
  if [ ! -d "$MODEL" ]; then
    ZIP="$ROOT/model_zoo/pnn_v2_fasterrcnn_640.zip"
    PLAN+=("download the PNN weights (~330 MB) from the project's v0.5 release|curl -L --fail -o $ZIP $WEIGHTS_URL")
    PLAN+=("unzip the weights into model_zoo/|unzip -q -o $ZIP -d $ROOT/model_zoo")
  fi
fi

# ---- report, confirm, run -------------------------------------------------------------------
if [ "${#PLAN[@]}" -eq 0 ] && [ "${#MANUAL[@]}" -eq 0 ]; then echo "Nothing to install: all requirements are met."; exit 0; fi
if [ "${#PLAN[@]}" -gt 0 ]; then
  echo "This script would:"; i=1
  for item in "${PLAN[@]}"; do printf '  %d. %s\n       $ %s\n' "$i" "${item%%|*}" "${item#*|}"; i=$((i+1)); done
fi
if [ "${#MANUAL[@]}" -gt 0 ]; then echo; echo "Manual steps (this script will not do these):"; for m in "${MANUAL[@]}"; do echo "  - $m"; done; fi
[ "$DRY" -eq 1 ] && { echo; echo "(dry run: nothing was changed)"; exit 0; }
[ "${#PLAN[@]}" -eq 0 ] && exit 1

if [ "$YES" -ne 1 ]; then
  printf '\nProceed? [y/N] '; read -r answer
  case "$answer" in y|Y|yes) ;; *) echo "Aborted; nothing changed."; exit 1;; esac
fi
mkdir -p "$ROOT/model_zoo"
for item in "${PLAN[@]}"; do
  echo; echo ">> ${item%%|*}"
  # shellcheck disable=SC2086   # commands are plain words without spaces in paths we generate
  if ! ${item#*|}; then echo "FAILED: ${item%%|*}" >&2; exit 1; fi
done
echo; echo "Done. Verifying:"; bash "$ROOT/scripts/check_requirements.sh"
