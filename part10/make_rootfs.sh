#!/bin/sh
# Build a small Ubuntu 24.04 root filesystem for GVisorSandbox, without docker.
# Usage: sudo ./make_rootfs.sh ./rootfs
#
# If you have docker, this one-liner gives you a rootfs too (gVisor OCI quick start style):
#   mkdir rootfs && docker export $(docker create python:3.12-slim) | tar -xf - -C rootfs
set -eu
OUT=${1:-rootfs}
CACHE=$(mktemp -d)
MIRROR=http://archive.ubuntu.com/ubuntu

# 1. Download the minimal Ubuntu package set plus python3 (no install step).
debootstrap --download-only --variant=minbase --include=python3-minimal \
  noble "$CACHE" "$MIRROR"
# The deepagents read/edit helpers import json, which lives in the full stdlib.
curl -sfo "$CACHE/var/cache/apt/archives/libpython3.12-stdlib.deb" \
  "$MIRROR/pool/main/p/python3.12/libpython3.12-stdlib_3.12.3-1_amd64.deb"

# 2. Unpack every .deb into the rootfs. No maintainer scripts run, which is fine
#    for a throwaway sandbox image.
mkdir -p "$OUT"
for deb in "$CACHE"/var/cache/apt/archives/*.deb; do
  dpkg-deb --fsys-tarfile "$deb" | tar -x --no-same-owner --keep-directory-symlink -C "$OUT"
done
[ -e "$OUT/usr/bin/sh" ] || ln -s dash "$OUT/usr/bin/sh"
[ -e "$OUT/usr/bin/python3" ] || ln -s python3.12 "$OUT/usr/bin/python3"
mkdir -p "$OUT/workspace"
rm -rf "$CACHE"
du -sh "$OUT"
