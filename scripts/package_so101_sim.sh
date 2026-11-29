#!/usr/bin/env bash
# Package the committed SO-101 sim assets (so101-asset branch) as dist/so101-sim.tar.gz.
# Usage: scripts/package_so101_sim.sh [--upload --version X.Y.Z]
set -euo pipefail
SIM=~/src/viam-mujoco-sim-so101
BRANCH=so101-asset
ORG=16518049-9dd3-479f-9644-c5d112aa42d8
UPLOAD=0 VERSION=
while [ $# -gt 0 ]; do
  case $1 in
    --upload) UPLOAD=1 ;;
    --version) VERSION=$2; shift ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
  shift
done
[ "$UPLOAD" = 0 ] || [ -n "$VERSION" ] || { echo "--upload needs --version" >&2; exit 2; }

cd "$(dirname "$0")/.."
STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
git -C "$SIM" archive "$BRANCH" assets/robotstudio_so101 | tar -x -C "$STAGE"
PKG=$STAGE/assets/robotstudio_so101
SHA=$(git -C "$SIM" rev-parse "$BRANCH")
# Recolor to the course's follower: white printed parts, purple base (the servos are already near-black).
# ponytail: colors eyeballed from the reference photos; tune here if the sim frames look off.
MJCF=$PKG/so101_new_calib.xml
sed -i.bak -e 's/rgba="1 0.82 0.12 1"/rgba="0.93 0.93 0.91 1"/' "$MJCF"
sed -i.bak -e '/name="base_so101_v2_material"/s/rgba="[^"]*"/rgba="0.45 0.25 0.72 1"/' "$MJCF"
rm -f "$MJCF.bak"
if grep -q 'rgba="1 0.82 0.12 1"' "$MJCF"; then echo "recolor missed a material" >&2; exit 1; fi
{
  echo "viam-mujoco-sim-so101 $BRANCH $SHA"
  grep -m1 'TheRobotStudio/SO-ARM100' "$PKG/README.md" | sed 's/^| *//; s/ *|$//'
  echo "Modified here: so101_new_calib.xml materials recolored (printed parts white, base purple) to match the SO-101 course follower; geometry unchanged."
} > "$PKG/SOURCE"
mkdir -p dist
tar -czf dist/so101-sim.tar.gz -C "$PKG" .
tar -tzf dist/so101-sim.tar.gz | grep -v '^\./assets/.' || true
echo "($(tar -tzf dist/so101-sim.tar.gz | grep -c '^\./assets/.') mesh files under assets/)"

if [ "$UPLOAD" = 1 ]; then
  viam packages upload --path=dist/so101-sim.tar.gz --org-id="$ORG" \
    --name=so101-sim --version="$VERSION" --type=archive
fi
