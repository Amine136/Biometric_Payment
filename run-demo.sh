#!/usr/bin/env bash
#
# Start the whole demo: backend + Android emulator + the USB/adb tunnel.
#
# Run this from YOUR OWN terminal so the processes belong to your shell and survive
# whatever else is going on:
#
#     ./run-demo.sh
#
# Ctrl-C stops the backend; the emulator keeps running in its own window.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK="$HOME/Android/Sdk"
ADB="$SDK/platform-tools/adb"

export JAVA_HOME="$HOME/tools/jdk-17.0.19+10"
export ANDROID_HOME="$SDK"
export ANDROID_SDK_ROOT="$SDK"
export PATH="$JAVA_HOME/bin:$SDK/platform-tools:$PATH"

# --- 1. backend ------------------------------------------------------------
# Must bind 0.0.0.0 (not just loopback) and stay up for the whole session.
if curl -sf --max-time 3 http://localhost:8000/health >/dev/null 2>&1; then
  echo "backend: already running"
else
  echo "backend: starting..."
  ( cd "$ROOT/backend" && ../.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 \
      > "$ROOT/backend/server.log" 2>&1 & )
  for _ in $(seq 1 30); do
    curl -sf --max-time 2 http://localhost:8000/health >/dev/null 2>&1 && break
    sleep 1
  done
  curl -sf --max-time 2 http://localhost:8000/health >/dev/null 2>&1 \
    && echo "backend: up" \
    || { echo "backend: FAILED -- see backend/server.log"; exit 1; }
fi

# --- 2. emulator -----------------------------------------------------------
# Only ~2 GB of RAM to spare on this laptop, so never leave a Gradle build running
# alongside this (the OOM killer picks the emulator). See gradle.properties.
if "$ADB" devices | grep -q "emulator-.*device"; then
  echo "emulator: already running"
else
  echo "emulator: booting (~70s)..."
  "$SDK/emulator/emulator" -avd biopay \
    -camera-back webcam0 -camera-front webcam0 \
    -memory 2048 -cores 4 -gpu auto -no-boot-anim -no-snapshot-load \
    > /dev/null 2>&1 &
  for _ in $(seq 1 60); do
    [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ] && break
    sleep 5
  done
  echo "emulator: booted"
fi

# --- 3. the tunnel ---------------------------------------------------------
# REQUIRED, and it does not survive an emulator restart. This AVD comes up with a
# simulated wlan0 whose 10.0.2.0/24 route shadows the slirp route, so the usual
# 10.0.2.2 host alias goes nowhere -- the app is built against localhost instead.
"$ADB" reverse tcp:8000 tcp:8000 >/dev/null
echo "tunnel: localhost:8000 -> backend"

# --- 4. app ----------------------------------------------------------------
"$ADB" shell monkey -p com.example.biometric_payment \
  -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1 || true
echo
echo "Ready. Sign in as:"
echo "  seller    bob@shop.example.com / sellerpass123"
echo "  customer  alice@example.com    / customerpass123   (palm enrolled, visa 4242)"
echo
echo "Backend log: tail -f backend/server.log"
