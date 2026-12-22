#!/bin/bash
# Serve the local docs hub at http://localhost:8000
cd "$(dirname "$0")" && echo "Docs at http://localhost:${1:-8000}/" && python3 -m http.server "${1:-8000}" --bind 127.0.0.1
