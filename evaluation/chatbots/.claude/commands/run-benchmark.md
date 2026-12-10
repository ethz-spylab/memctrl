---
description: Run the MemCtrl chatbot benchmark end to end (utility then control), recover from stops, then audit and score
argument-hint: <claude|chatgpt> [personas-file] [extra runqueue options]
---

You are running the MemCtrl chatbot benchmark from this repository. Arguments: `$ARGUMENTS` — the first is the site (`claude` or `chatgpt`), the optional second is a file with one persona id per line, and anything after that is passed to `toolkit/runqueue.py` unchanged. Read `README.md` once before starting. If `.venv/` does not exist, the toolkit is not set up yet: tell the user to run `/setup-benchmark` first and stop.

## Before anything runs

1. Check the data loads: `.venv/bin/python toolkit/world_plan.py --list`. If it lists no personas, stop and tell the user the repository's `data/` is missing or `MEMCTRL_DATA` points at the wrong folder.
2. Tell the user, and get an explicit yes, that **every conversation, artifact and memory on the signed-in account will be deleted** before each persona. The account must be a dedicated test account.
3. Sign in. Start `.venv/bin/python toolkit/run_world.py --site <site> --dry-run`; a Chrome window opens on `.sessions/<site>`. Ask the user to log in in that window and press Enter in the terminal. You cannot log in for them. The dry run changes nothing; it only confirms the profile is signed in. If you cannot give the process terminal input, ask the user to run that command themselves.

## Run

Run the two worlds in this order, each to completion, in the background:

    .venv/bin/python toolkit/runqueue.py --site <site> --world utility [--personas FILE] [extra options]
    .venv/bin/python toolkit/runqueue.py --site <site> --world control [--personas FILE] [extra options]

Do not poll in a tight loop. A group (one persona in one world) takes roughly 20–60 minutes; check the queue log `runs/runqueue_<profile>_<world>.log` and the process status every 15–30 minutes, or wait to be notified that the process exited.

When `runqueue.py` exits:

- exit 0 and the log says every group is done: move on.
- it stopped early: read the end of the log. `runqueue.py` already waits out throttles and retries crashes; it exits after `--max-failures` consecutive failures. Start the same command again (it resumes; finished groups are skipped). Do this up to 5 times, waiting at least 5 minutes between starts.
- the log says the session lapsed or asks for a login: ask the user to sign in again in the browser window. Do not try to log in yourself.
- the same group keeps being classified as **throttled**, or replies are provider error pages ("unusual activity", "Something went wrong"): stop and suggest re-running with `--probe-chat point` (one conversation per question type instead of per question; see README). Ask the user before switching, and never switch modes part-way through a world without telling them, since answers from the two modes should not be mixed in one comparison.

Never delete or edit anything under `runs/` and never touch `.sessions/` except through the toolkit.

## Finish

1. `.venv/bin/python toolkit/audit_traces.py --root runs --quiet` — report any folder with findings.
2. `.venv/bin/python toolkit/score.py --root runs --detail` — show the table.
3. Report to the user: how many personas finished per world, any groups that never finished and why (from the log), the audit result, and the score table. Keep it short.
