#!/bin/sh
set -eu
dest=private/upstream/spint.py
digest=855b9d06e9c22ca1c1ded78df4ec15af875707bace78b5528499f05f7a212519
url=https://raw.githubusercontent.com/shlizee/SPINT/c1784d0f770e6df672af3cfa7391423b5e5884be/src/models/components/spint.py
if test -L "$dest"; then
    echo "Refusing a symbolic link at $dest" >&2
    exit 1
fi
if test -e "$dest"; then
    printf '%s  %s\n' "$digest" "$dest" | shasum -a 256 -c -
    exit 0
fi
mkdir -p private/upstream
tmp=$(mktemp private/upstream/spint.XXXXXXXX)
trap 'rm -f "$tmp"' EXIT
curl --fail --retry 3 --location --proto '=https' "$url" -o "$tmp"
printf '%s  %s\n' "$digest" "$tmp" | shasum -a 256 -c -
# A simultaneous writer cannot overwrite the destination.
ln "$tmp" "$dest"
