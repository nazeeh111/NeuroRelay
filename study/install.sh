#!/bin/sh
set -eu
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.0'
python -m pip install -r study/requirements.txt
# Only the runner + NWB reader are used. Avoid optional DANDI CLI/plotting stacks.
python -m pip install --no-deps 'falcon-challenge @ git+https://github.com/snel-repo/falcon-challenge.git@770c9b9597b8f58bf67b5a9ec6401ef705a2cb0f'
