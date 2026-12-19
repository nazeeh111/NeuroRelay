#!/bin/sh
set -eu
mkdir -p private/upstream
curl --fail --retry 3 --location 'https://raw.githubusercontent.com/shlizee/SPINT/c1784d0f770e6df672af3cfa7391423b5e5884be/src/models/components/spint.py' -o private/upstream/spint.py
echo '855b9d06e9c22ca1c1ded78df4ec15af875707bace78b5528499f05f7a212519  private/upstream/spint.py' | shasum -a 256 -c -
