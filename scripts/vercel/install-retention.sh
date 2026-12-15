#!/bin/bash
# Run as the signed-in Mac user. The loaded job never executes code from a worktree.
set -euo pipefail
umask 077
[[ $(uname -s) == Darwin ]] || { echo "This installer needs macOS." >&2; exit 1; }
label=com.davidvayn.pokersolver-retention
domain="gui/$(id -u)"
state="$HOME/Library/Application Support/PokerSolver/retention"
plist="$HOME/Library/LaunchAgents/$label.plist"
source_dir="$(cd "$(dirname "$0")" && pwd)"
node_dir="$(dirname "$(command -v node)")"

node --test "$source_dir/retention.test.mjs"
mkdir -p "$state" "$HOME/Library/LaunchAgents"
cd "$state"
# Install separately from the application and temporary npx caches.
npm install --prefix "$state" --ignore-scripts --no-fund --no-audit --save-exact vercel@69.1.0
export PATH="$state/node_modules/.bin:$node_dir:/usr/bin:/bin:/usr/sbin:/sbin"
export VERCEL_TELEMETRY_DISABLED=1
test -x "$state/node_modules/.bin/vercel"
node "$source_dir/retention.mjs"

# Keep the dry run and the executable on disk independent of future Git pulls.
if launchctl print "$domain/$label" >/dev/null 2>&1; then
  launchctl bootout "$domain/$label"
fi
install -m 600 "$source_dir/retention.mjs" "$state/retention.mjs"
plutil -create xml1 "$plist"
plutil -insert Label -string "$label" "$plist"
plutil -insert WorkingDirectory -string "$state" "$plist"
plutil -insert ProgramArguments -array "$plist"
plutil -insert ProgramArguments.0 -string /bin/sh "$plist"
plutil -insert ProgramArguments.1 -string '-c' "$plist"
plutil -insert ProgramArguments.2 -string 'exec node retention.mjs --apply > last-run.log 2>&1' "$plist"
plutil -insert EnvironmentVariables -dictionary "$plist"
plutil -insert EnvironmentVariables.PATH -string "$PATH" "$plist"
plutil -insert EnvironmentVariables.VERCEL_TELEMETRY_DISABLED -string 1 "$plist"
# A calendar event missed during sleep runs on wake. No login trigger.
plutil -insert StartCalendarInterval -dictionary "$plist"
plutil -insert StartCalendarInterval.Hour -integer 18 "$plist"
plutil -insert StartCalendarInterval.Minute -integer 0 "$plist"
plutil -insert ProcessType -string Background "$plist"
plutil -lint "$plist"
launchctl bootstrap "$domain" "$plist"
echo "Loaded $label. Last check: $state/last-run.log"
