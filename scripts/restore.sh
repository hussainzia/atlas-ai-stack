#!/usr/bin/env bash
# Restore a backup made by scripts/backup.sh.
#
# Usage:  scripts/restore.sh backups/atlas-20261206-101500.tar.gz
# Stops the stack, replaces the redis and qdrant volumes and data/, then starts it again.
# config/ and .env are NOT overwritten; they are extracted to restored-config/ for you to compare.
set -euo pipefail
cd "$(dirname "$0")/.."

archive="${1:?usage: scripts/restore.sh <backup.tar.gz>}"
[ -f "$archive" ] || { echo "No such file: $archive"; exit 1; }
project="${COMPOSE_PROJECT_NAME:-atlas}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# Refuse archives with absolute paths or ".." before extracting anything.
if tar -tzf "$archive" | grep -qE '(^/|(^|/)\.\.(/|$))'; then
  echo "Refusing: the archive contains unsafe paths."; exit 1
fi
tar -xzf "$archive" -C "$work"
[ -f "$work/manifest.json" ] || { echo "Not an Atlas backup (no manifest.json)."; exit 1; }
for f in redis.tar.gz qdrant.tar.gz; do
  [ -f "$work/$f" ] || { echo "Backup is missing $f."; exit 1; }
  tar -tzf "$work/$f" >/dev/null || { echo "$f is damaged."; exit 1; }
done

read -r -p "This replaces the current Redis and Qdrant data and data/. Continue? [y/N] " ans
[ "$ans" = "y" ] || [ "$ans" = "Y" ] || { echo "Cancelled."; exit 1; }

echo "Stopping the stack..."
docker compose down >/dev/null

for vol in redis qdrant; do
  echo "Restoring volume ${project}_${vol}..."
  docker volume create "${project}_${vol}" >/dev/null
  docker run --rm -v "${project}_${vol}:/to" -v "$work:/from:ro" alpine:3.20 \
    sh -c "find /to -mindepth 1 -delete && tar -xzf /from/${vol}.tar.gz -C /to"
done

if [ -f "$work/data.tar.gz" ]; then
  [ -d data ] && mv data "data.before-restore-$(date +%Y%m%d-%H%M%S)"
  tar -xzf "$work/data.tar.gz"
fi
mkdir -p restored-config && tar -xzf "$work/config.tar.gz" -C restored-config

echo "Starting the stack..."
docker compose up -d >/dev/null
echo "Restored. Your old data/ (if any) was moved aside; the backup's config is in restored-config/."
