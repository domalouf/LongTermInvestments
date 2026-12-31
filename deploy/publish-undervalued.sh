#!/usr/bin/env bash
#
# Nightly: refresh the price cache and interest rates, add today to the forward track record,
# regenerate the public "undervalued today" snapshot and its record page, and copy the static files
# into the domalouf.com web root.
#
# Runs on the always-on server (`lts`), which also serves domalouf.com, so the
# default target is a local path. See deploy/README.md for one-time setup.
#
# Config via environment (all optional):
#   LTI_VENV         virtualenv dir                (default: <repo>/venv)
#   LTI_STAGING      local dir for generated files (default: <repo>/build/invest)
#   LTI_DEST      rsync destination             (default: ~/site/www/invest/)
#   LTI_TOP_N        rows to publish               (default: 20)
#   LTI_SKIP_PRICES  set to 1 to skip the price refresh
#   LTI_TRACK_BACKUP rsync destination for a copy of data/track/ (e.g. "host:lti-track/");
#                    the shipped unit sets ~/backups/lti-track/, a second copy on this
#                    machine — lti-track-pull.timer on another one takes it off the disk
#   LTI_UNDERVALUED_ARGS  extra flags for `lti undervalued` (e.g. "--min-profit-years 5")
#
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv="${LTI_VENV:-$repo/venv}"
staging="${LTI_STAGING:-$repo/build/invest}"
dest="${LTI_DEST:-$HOME/site/www/invest/}"
top_n="${LTI_TOP_N:-20}"

log() { printf '==> %s  %s\n' "$(date -u +%FT%TZ)" "$*"; }

# shellcheck disable=SC1091
source "$venv/bin/activate"
cd "$repo"

# one job at a time on the data: the weekly fundamentals rebuild (update-fundamentals.sh)
# rewrites the tables this reads, so wait for it rather than rank on a half-written one
exec 9>"$repo/data/.lti.lock"
flock -w 1500 9 || { log "another lti job still holds data/.lti.lock — giving up"; exit 1; }

if [[ "${LTI_SKIP_PRICES:-0}" != "1" ]]; then
  log "refreshing price cache"
  lti refresh-prices
fi

# the valuations discount at today's 10-year Treasury; without a fresh reading
# they fall back to a fixed rate, so a failure here isn't worth stopping for
log "refreshing interest rates"
lti fetch-rates || log "rate refresh failed — valuing at the cached or fixed rates"

# the track record is append-only: a missed night is a gap, not a reason to
# hold back the public snapshot
log "recording today's holdings for the track record"
lti track-record || log "track record failed — continuing"
if [[ -n "${LTI_TRACK_BACKUP:-}" ]]; then
  [[ "$LTI_TRACK_BACKUP" == *:* ]] || mkdir -p "$LTI_TRACK_BACKUP"   # a local path: make it
  rsync -a "$repo/data/track/" "$LTI_TRACK_BACKUP" || log "track record backup failed — continuing"
fi

log "generating snapshot -> $staging"
rm -rf "$staging"
mkdir -p "$staging"
# shellcheck disable=SC2086
lti undervalued --top "$top_n" ${LTI_UNDERVALUED_ARGS:-} --out "$staging"

log "publishing -> $dest"
rsync -az --delete "$staging/" "$dest"

log "done"
