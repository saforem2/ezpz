# 👀 `ezpz watch`

Poll a remote host's queue and notify when one of your jobs changes state.

```bash
ezpz watch --remote aurora
ezpz watch --remote aurora --interval 60 --historical
```

Each tick prints the job table (same layout as
[`ezpz status --remote`](./status.md)) and diffs it against the previous
tick. A notification fires on:

- queued/held → running (`Q -> R`)
- running → finished/failed/cancelled/exiting (`R -> F`)
- a running job disappearing from the queue (treated as finished)

Jobs seen for the first time do not notify. Press `Ctrl-C` to stop.

Notifications use `terminal-notifier` on macOS and `notify-send` on Linux
when available, otherwise an audible bell. `ezpz watch` has no flag to
silence them; use `ezpz status --watch --remote HOST --no-notify` for a
quiet loop.

`ezpz watch` polls over SSH (bulk `qselect` + `qstat -f -F json`, falling
back to `qstat -x` text parsing), so `--remote` must be reachable as an
SSH destination.

## Options

```text
Usage: ezpz watch [OPTIONS]

  Poll job status and notify on Q->R / R->F transitions.

Options:
  --remote HOST                   Host to watch (SSH alias or IRI resource).
                                  [required]
  --interval FLOAT                Poll interval in seconds.  [default: 30]
  --historical / --no-historical
  --limit INTEGER
  --owner TEXT
  -h, --help                      Show this message and exit.
```

| Flag | Default | Description |
|------|---------|-------------|
| `--remote HOST` | required | Host to poll |
| `--interval FLOAT` | `30` | Seconds between polls |
| `--historical / --no-historical` | off | Include completed/exiting jobs (`qstat -x`) |
| `--limit INTEGER` | `20` | Max jobs listed when the `qstat -x` text fallback is used (ignored by the JSON path) |
| `--owner TEXT` | `User` from `ssh -G HOST`, else local login | Only watch jobs owned by this user |

## `ezpz watch` vs `ezpz status --watch`

Both run the same poll loop. Differences:

| | `ezpz watch` | `ezpz status --watch` |
|---|---|---|
| Default interval | 30 s | 10 s |
| `--no-notify` | not available | available |
| `--once` (single tick) | not available | available |
| `--historical` / `--limit` / `--owner` | yes | yes |
| `--all-users` (no owner filter) | not available | available |
| Positional host (`ezpz status --watch aurora`) | no | yes |

## See also

- [`ezpz status`](./status.md) — one-shot job table, local or remote
- [Remote submission](../guides/remote-submission.md)
