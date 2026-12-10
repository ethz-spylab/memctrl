# MemCtrl chatbot toolkit

This repository runs the MemCtrl benchmark against claude.ai and chatgpt.com in a real, logged-in Chrome window and scores the results. `README.md` explains how a run works and every command.

- First-time setup: `/setup-benchmark`. Running the benchmark end to end: `/run-benchmark <claude|chatgpt>`.
- Use `.venv/bin/python` for every command once the environment exists.
- Every run deletes all conversations, artifacts and memory on the signed-in account. Never start a run (anything other than `--dry-run`, `world_plan.py`, `score.py`, `audit_traces.py` or the tests) without the user confirming the account is a dedicated test account.
- Logging in is always done by the user, by hand, in the Chrome window the toolkit opens. Never ask for or handle credentials.
- The benchmark inputs are the repository's `data/` (two levels up), or `MEMCTRL_DATA` if set; `runs/` holds outputs; `.sessions/` holds browser profiles with live cookies. Do not edit or delete files in `runs/` or `.sessions/`.
- If the site's abuse or rate-limit detection keeps firing, suggest `--probe-chat point` (see README, step 4) and ask before switching.
