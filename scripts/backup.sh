#!/usr/bin/env bash
# Back up everything Atlas keeps between restarts:
#   redis   team spend (monthly budgets) and rate-limit state
#   qdrant  the vector index used by the Mentor's RAG
#   data/   files the Mentor ingested
#   .env and config/  your settings (the archive contains secrets: keep it private)
#
# Usage:  scripts/backup.sh [backups-dir] [keep]     default: ./backups, keep the newest 7
# Redis and Qdrant are paused for a few seconds so their files are consistent.
set -euo pipefail
cd "$(dirname "$0")/.."

out_dir="${1:-backups}"
keep="${2:-7}"
project="${COMPOSE_PROJECT_NAME:-atlas}"
stamp="$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"; docker compose start redis qdrant >/dev/null 2>&1 || true' EXIT

echo "Flushing Redis to disk..."
docker compose exec -T redis redis-cli SAVE >/dev/null

echo "Pausing redis and qdrant..."
docker compose stop redis qdrant >/dev/null

for vol in redis qdrant; do
  echo "Copying volume ${project}_${vol}..."
  docker run --rm -v "${project}_${vol}:/from:ro" -v "$work:/to" alpine:3.20 \
    tar -czf "/to/${vol}.tar.gz" -C /from .
done

echo "Starting redis and qdrant again..."
docker compose start redis qdrant >/dev/null

[ -d data ] && tar -czf "$work/data.tar.gz" data
tar -czf "$work/config.tar.gz" config $( [ -f .env ] && echo .env )
printf '{"format":1,"created":"%s","project":"%s"}\n' "$stamp" "$project" > "$work/manifest.json"

archive="$out_dir/atlas-$stamp.tar.gz"
tar -czf "$archive.partial" -C "$work" .
mv "$archive.partial" "$archive"
chmod 600 "$archive"
echo "Backup written: $archive"

# Keep only the newest $keep backups.
ls -1t "$out_dir"/atlas-*.tar.gz 2>/dev/null | tail -n +"$((keep + 1))" | xargs -r rm -f
