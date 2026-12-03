#!/usr/bin/env bash
set -euo pipefail

REPO="${1:?Pass the Bench2Drive 0.0.3 checkout path}"
EXPECTED=2645714eb1f3a100217928dd113093cae0779f36
test "$(git -C "$REPO" rev-parse HEAD)" = "$EXPECTED"

for path in \
  leaderboard/leaderboard/utils/route_parser.py \
  scenario_runner/srunner/tools/route_parser.py \
  scenario_runner/srunner/tools/scenario_parser.py; do
  file="$REPO/$path"
  if grep -q 'scenario.getchildren()' "$file"; then
    sed -i 's/scenario\.getchildren()/list(scenario)/g' "$file"
  fi
done

if grep -R -n 'getchildren()' "$REPO/leaderboard" "$REPO/scenario_runner" \
    --include='*.py'; then
  echo 'Unsupported getchildren() call remains' >&2
  exit 1
fi
git -C "$REPO" diff --check
git -C "$REPO" diff | sha256sum
