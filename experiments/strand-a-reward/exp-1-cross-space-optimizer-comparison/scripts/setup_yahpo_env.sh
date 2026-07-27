#!/usr/bin/env bash
# Idempotently set up a standalone Python venv at ~/.venv-yahpo for the YAHPO
# Gym runner. Kept separate from the exp-1 uv project because yahpo_gym pins
# numpy<2.0.0 while exp-1 ships numpy 2.x. Also clones the yahpo_data
# surrogate-models repo (~520 MB, 14 scenarios) and writes
# ~/.config/yahpo_gym pointing at it.
#
# Safe to invoke many times; each step skips when its target already exists.
# Designed to run as the first task in the YAHPO enqueue chain (priority 6
# so it admits before the seed-search tasks at priority 5).

set -euo pipefail

VENV="$HOME/.venv-yahpo"
DATA="$HOME/yahpo_data"
CONFIG="$HOME/.config/yahpo_gym"

if [ ! -d "$VENV" ] || [ ! -x "$VENV/bin/pip" ]; then
    echo "[yahpo-setup] creating venv at $VENV (uv venv --seed --python 3.11)"
    rm -rf "$VENV"
    # --seed bootstraps pip + setuptools + wheel into the venv (uv venv is bare by default)
    uv venv "$VENV" --seed --python 3.11
fi

echo "[yahpo-setup] installing/updating yahpo_gym + optuna + numpy<2 + cmaes into $VENV"
"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet \
    "yahpo_gym==1.0.2" \
    "optuna>=3.0.0" \
    "numpy<2.0.0" \
    "configspace<0.7" \
    "onnxruntime>=1.10.0" \
    "cmaes>=0.10.0"

if [ ! -d "$DATA" ]; then
    echo "[yahpo-setup] cloning yahpo_data to $DATA"
    git clone --depth 1 https://github.com/slds-lmu/yahpo_data "$DATA"
fi

if [ ! -f "$CONFIG" ]; then
    echo "[yahpo-setup] writing $CONFIG -> data_path=$DATA"
    "$VENV/bin/python" -c "
from yahpo_gym.local_config import local_config
local_config.init_config(data_path='$DATA')
"
fi

echo "[yahpo-setup] verifying setup"
"$VENV/bin/python" -c "
from yahpo_gym import benchmark_set
b = benchmark_set.BenchmarkSet('lcbench')
b.set_instance('167190')
print('  scenarios available:', len([s for s in __import__('yahpo_gym').list_scenarios()]))
print('  lcbench instance 167190 ok')
" 2>&1 | grep -v 'Please make' | grep -v figshare | grep -v Zimmer
echo "[yahpo-setup] done"
