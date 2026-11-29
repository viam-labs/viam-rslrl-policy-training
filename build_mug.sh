#!/usr/bin/env bash
# Builds dist/mug-push-train.tar.gz for `viam training-script upload` (same staging as build_duck.sh).
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
stage=$(mktemp -d)
mkdir -p "$stage/model" dist
cp model/__init__.py model/harness.py model/viam_upload.py model/viam_package.py "$stage/model/"  # not package.py: it imports rl_insert
cat > "$stage/model/training.py" <<'PY'
"""Viam runs `python3 -m model.training`: the mug-push job's entry is mug_push.train.main."""
from mug_push.train import main

if __name__ == "__main__":
    main()
PY
rsync -a --exclude __pycache__ mug_push "$stage/"
cp mug_push/setup.py "$stage/setup.py"
(cd "$stage" && COPYFILE_DISABLE=1 uvx --from build pyproject-build --sdist --outdir "$root/dist" . >/dev/null)
mv dist/mug_push_train-*.tar.gz dist/mug-push-train.tar.gz
rm -rf "$stage"
tar -tzf dist/mug-push-train.tar.gz | grep -E "model/training.py|so101_new_calib.xml|rig.json"
