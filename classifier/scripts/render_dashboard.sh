#!/usr/bin/env bash
# Grafana-Dashboard als PNG exportieren (für docs/screenshot_dashboard.png).
#
# Voraussetzungen:
#   docker compose up -d                        # classifier + prometheus + grafana
#   docker compose --profile load run --rm loadtest   # parallel Last fahren
#
# Verwendung:
#   scripts/render_dashboard.sh [datei]         # Default: docs/screenshot_dashboard.png
#
# Der Renderer läuft im Profil "render"; Grafana ist über GF_RENDERING_SERVER_URL
# damit verbunden (docker-compose.yml).
set -euo pipefail

cd "$(dirname "$0")/.."

OUT="${1:-docs/screenshot_dashboard.png}"
WIDTH="${WIDTH:-1600}"
HEIGHT="${HEIGHT:-1100}"

docker compose --profile render up -d grafana-image-renderer
docker compose up -d grafana

mkdir -p "$(dirname "$OUT")"
curl -s -u admin:admin -o "$OUT" \
  "http://localhost:3000/render/d/nlp-classifier?width=${WIDTH}&height=${HEIGHT}&timeout=120"

file "$OUT"
echo "Dashboard-PNG geschrieben: $OUT"
