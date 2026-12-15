# PokerSolver production retention

A per-user macOS LaunchAgent checks Vercel once daily at 6 PM local time.
Login does not trigger cleanup. Missed checks during sleep run once on wake.
It uses the signed-in Vercel CLI and a private copy of the script. No GitHub
secret, webhook or server process is required. While the Mac is asleep,
signed out or offline, extra builds can accumulate. The next online check
with a valid login processes the backlog.

The job keeps the newest promoted `main` release serving both production
aliases and the preceding successful release. Both must be marked rollback
candidates by Vercel. It skips previews, failed builds, other branches and
aliased releases. An incomplete inventory, an unexpected promotion or a
rollback stops deletion. If Vercel paginates either inventory at 100 entries,
review it manually before resuming. The job checks the live pair and aliases
again before each removal and verifies the result afterward.

## Install or update

With Node, npm and the project's Vercel CLI login available, review the script
and run `bash scripts/vercel/install-retention.sh` from the repository root.
Installation runs tests and a dry run, then schedules **live cleanup**. The copy
in Application Support stays fixed until the installer runs again.

## Inspect or disable

```sh
label=com.davidvayn.pokersolver-retention
state="$HOME/Library/Application Support/PokerSolver/retention"
launchctl print "gui/$(id -u)/$label"
cat "$state/last-run.log"
(cd "$state" && PATH="$state/node_modules/.bin:$PATH" node retention.mjs)  # dry run
```

If the login expires, run `"$state/node_modules/.bin/vercel" login`.
To stop the job and prevent loading at the next login, run the following
with the same label.

```sh
launchctl bootout "gui/$(id -u)/$label"
mv "$HOME/Library/LaunchAgents/$label.plist" "$state/disabled.plist"
```
