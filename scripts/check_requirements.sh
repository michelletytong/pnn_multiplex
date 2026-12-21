#!/usr/bin/env bash
# Read-only inventory of this machine against what pnn_multiplex needs.
# Changes nothing. Exits non-zero if anything required is missing.
#
#   bash scripts/check_requirements.sh
#
# Package versions are NOT written here: they are read from environment/requirements-*.txt.
# Only minimums that file cannot express (Python version, RAM, disk) are set below.
set -u

# ---- minimums not expressible in the requirements files -------------------------------
MIN_RAM_GB=8          # assumed minimum for Cellpose + napari on full-size images (not measured)
MIN_DISK_GB=15        # assumed: three environments (torch) + ~330 MB weights + your images
# environment name | python major.minor | requirements file
ENVS="pnn-analysis|3.11|requirements-analysis.txt pnn-seg|3.11|requirements-seg.txt cpn|3.8|requirements-cpn.txt"
CPN_TAG="v0.5"        # tag of the PNN detector repo that matches the weights
# ----------------------------------------------------------------------------------------

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FAIL=0
row() {  # row <item> <PASS|FAIL|MISSING|WARN|INFO> <detail>
  printf '%-30s %-8s %s\n' "$1" "$2" "$3"
  case "$2" in FAIL|MISSING) FAIL=1 ;; esac
}
cfg_value() { sed -nE "s/^[[:space:]]*$1:[[:space:]]*([^ #]+).*/\1/p" "$ROOT/config.yaml" | head -1; }

printf '%-30s %-8s %s\n' ITEM STATUS DETAIL
printf '%-30s %-8s %s\n' ---- ------ ------

# ---- machine ----------------------------------------------------------------------------
OS="$(uname -s)"; ARCH="$(uname -m)"
case "$OS" in
  Darwin) OS_VER="macOS $(sw_vers -productVersion 2>/dev/null)";;
  Linux)  OS_VER="$( . /etc/os-release 2>/dev/null && echo "$PRETTY_NAME" || echo Linux)";;
  *)      OS_VER="$OS";;
esac
row "operating system" INFO "$OS_VER, $ARCH"
case "$OS" in Darwin|Linux) ;; *) row "OS supported" WARN "untested OS; on Windows use check_requirements.ps1";; esac

if [ "$OS" = Darwin ]; then RAM_KB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1024 ))
else RAM_KB=$(awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null || echo 0); fi
RAM_GB=$(( RAM_KB / 1024 / 1024 ))
if [ "$RAM_GB" -ge "$MIN_RAM_GB" ]; then row "RAM" PASS "${RAM_GB} GB (min $MIN_RAM_GB)"
else row "RAM" FAIL "${RAM_GB} GB (min $MIN_RAM_GB)"; fi

DISK_GB=$(( $(df -Pk "$ROOT" | awk 'NR==2 {print $4}') / 1024 / 1024 ))
if [ "$DISK_GB" -ge "$MIN_DISK_GB" ]; then row "free disk" PASS "${DISK_GB} GB free (min $MIN_DISK_GB)"
else row "free disk" FAIL "${DISK_GB} GB free (min $MIN_DISK_GB)"; fi

if command -v nvidia-smi >/dev/null 2>&1; then row "accelerator" INFO "NVIDIA GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
elif [ "$OS" = Darwin ] && [ "$ARCH" = arm64 ]; then row "accelerator" INFO "Apple Silicon (MPS)"
else row "accelerator" INFO "none found; detection runs on CPU (works, slower)"; fi

if [ "$OS" = Linux ] && [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
  row "display" WARN "none found; the napari curation windows and GUI tests need one"
else row "display" INFO "assumed available"; fi

# ---- tools ------------------------------------------------------------------------------
for tool in git make; do
  if command -v "$tool" >/dev/null 2>&1; then row "$tool" PASS "$("$tool" --version 2>&1 | head -1)"
  else row "$tool" MISSING "not on PATH"; fi
done
HAVE_CONDA=0
if command -v conda >/dev/null 2>&1; then HAVE_CONDA=1; row "conda" PASS "$(conda --version 2>&1)"
else row "conda" MISSING "not on PATH (install Miniconda; open a NEW terminal afterwards)"; fi

# ---- environments and their pinned packages ---------------------------------------------
PROBLEMS=""
for spec in $ENVS; do
  name="${spec%%|*}"; rest="${spec#*|}"; pyver="${rest%%|*}"; reqfile="$ROOT/environment/${rest#*|}"
  if [ "$HAVE_CONDA" -eq 0 ]; then row "env: $name" MISSING "conda not available"; continue; fi
  if ! conda env list 2>/dev/null | awk '{print $1}' | grep -qx "$name"; then
    row "env: $name" MISSING "not created"; continue; fi
  found_py="$(conda run -n "$name" python -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)"
  if [ "$found_py" != "$pyver" ]; then row "env: $name" FAIL "python $found_py, need $pyver"; continue; fi
  result="$(conda run -n "$name" python -I "$ROOT/scripts/_check_packages.py" "$reqfile" 2>&1)"
  summary="$(echo "$result" | grep -E '^[0-9]+ [0-9]+ [0-9]+ [0-9]+$' | head -1)"
  set -- $summary
  if [ "$#" -ne 4 ]; then row "env: $name" FAIL "package check could not run: $(echo "$result" | tail -1)"; continue; fi
  if [ "$#" -eq 4 ] && [ "$3" -eq 0 ] && [ "$4" -eq 0 ]; then
    row "env: $name" PASS "python $found_py, $2/$1 pinned packages match"
  else
    row "env: $name" FAIL "python $found_py, packages: $summary (pinned ok missing wrong)"
    PROBLEMS="$PROBLEMS
[$name]
$(echo "$result" | grep -E '^(missing|wrong)' | head -8)"
  fi
done

# ---- external PNN detector: repo + weights ---------------------------------------------
CPN_REPO="$(cfg_value cpn_repo)"; PNN_MODEL="$(cfg_value pnn_model)"
case "$CPN_REPO" in /*) ;; *) CPN_REPO="$ROOT/$CPN_REPO";; esac
case "$PNN_MODEL" in /*) ;; *) PNN_MODEL="$ROOT/$PNN_MODEL";; esac
if [ -f "$CPN_REPO/predict.py" ]; then
  tag="$(git -C "$CPN_REPO" describe --tags --exact-match 2>/dev/null || echo 'not exactly a tag')"
  if [ "$tag" = "$CPN_TAG" ]; then row "PNN detector repo" PASS "$CPN_REPO @ $tag"
  else row "PNN detector repo" WARN "at '$(git -C "$CPN_REPO" describe --tags --always 2>/dev/null)', weights are for $CPN_TAG (OK only if you know this commit works)"; fi
else row "PNN detector repo" MISSING "$CPN_REPO (needed only for PNN detection)"; fi
if [ -d "$PNN_MODEL" ]; then row "PNN weights" PASS "$PNN_MODEL"
else row "PNN weights" MISSING "$PNN_MODEL (needed only for PNN detection)"; fi

if [ -n "$PROBLEMS" ]; then echo; echo "Package problems (first few per environment):$PROBLEMS"; fi
echo
if [ "$FAIL" -eq 0 ]; then echo "All requirements met."; else
  echo "Something is missing. Preview the fix with:  bash scripts/install.sh --dry-run"; fi
exit "$FAIL"
