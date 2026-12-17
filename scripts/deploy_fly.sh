#!/usr/bin/env bash
# One-time Fly.io deploy. Creates the app and volume, sets the admin/demo keys, deploys.
# ANTHROPIC_API_KEY is NOT handled here: set it yourself afterwards with
#   fly secrets set ANTHROPIC_API_KEY=... -a <app>
set -euo pipefail
APP=$(grep '^app' fly.toml | cut -d'"' -f2)
REGION=$(grep '^primary_region' fly.toml | cut -d'"' -f2)
fly apps create "$APP" --org personal
fly volumes create evals_data --size 1 --region "$REGION" -a "$APP" --yes
ADMIN=$(openssl rand -hex 16); DEMO=$(openssl rand -hex 8)
printf 'ADMIN_KEY=%s\nDEMO_KEY=%s\n' "$ADMIN" "$DEMO" > .fly-keys.local
chmod 600 .fly-keys.local
printf 'ADMIN_KEY=%s\nDEMO_KEY=%s\n' "$ADMIN" "$DEMO" | fly secrets import -a "$APP" --stage
fly deploy -a "$APP"
echo "Deployed: https://$APP.fly.dev  (keys saved in .fly-keys.local, gitignored)"
