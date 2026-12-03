#!/usr/bin/env bash
set -euo pipefail

BASE=/workspace/tcp_eval
CARLA="$BASE/carla"
mkdir -p "$CARLA/Import" "$BASE/logs"
exec > >(tee -a "$BASE/logs/setup_carla.log") 2>&1

if [[ ! -f "$CARLA/CarlaUE4.sh" ]]; then
  curl --fail --location --continue-at - --retry 5 --retry-all-errors \
    --connect-timeout 20 --output "$BASE/CARLA_0.9.15.tar.gz" \
    https://downloads.carlasim.com/Linux/CARLA_0.9.15.tar.gz
  test "$(stat -c %s "$BASE/CARLA_0.9.15.tar.gz")" -eq 8386636048
  tar -xzf "$BASE/CARLA_0.9.15.tar.gz" -C "$CARLA" --no-same-owner
fi

if ! find "$CARLA" -name 'Town13.umap' -print -quit | grep -q .; then
  curl --fail --location --continue-at - --retry 5 --retry-all-errors \
    --connect-timeout 20 --output "$CARLA/Import/AdditionalMaps_0.9.15.tar.gz" \
    https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/AdditionalMaps_0.9.15.tar.gz
  gzip -t "$CARLA/Import/AdditionalMaps_0.9.15.tar.gz"
  (cd "$CARLA" && bash ImportAssets.sh)
fi

test -f "$CARLA/CarlaUE4.sh"
find "$CARLA" -name 'Town13.umap' -print -quit | grep -q .
chmod -R a+rX "$CARLA"
chmod a+x "$CARLA/CarlaUE4.sh" "$CARLA/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"
mkdir -p "$CARLA/CarlaUE4/Saved"
chown -R ubuntu:ubuntu "$CARLA/CarlaUE4/Saved"
ldd "$CARLA/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping" > "$BASE/logs/carla_ldd.txt"
if grep -q 'not found' "$BASE/logs/carla_ldd.txt"; then
  cat "$BASE/logs/carla_ldd.txt"
  exit 1
fi
echo CARLA_SETUP_COMPLETE
