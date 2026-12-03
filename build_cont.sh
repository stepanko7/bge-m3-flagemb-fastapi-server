#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Build the image locally. Compose users do not need this script:
#   docker compose -f docker-compose.bge-m3.yml up -d --build
docker build -t bge-m3-flagemb-fastapi-server .
