---
description: Set up the MemCtrl chatbot toolkit on this machine (Python env, Chrome, data check, sign-in)
argument-hint: [claude|chatgpt]
---

Set up this repository so the user can run the MemCtrl chatbot benchmark. `$ARGUMENTS` optionally names the site to sign in to (`claude` or `chatgpt`); if it is empty, ask which site(s) they want to test. Work through the steps in order, report each result in one line, and stop at the first step that fails with a clear explanation of what the user needs to do.

1. **Machine.** The toolkit drives a visible Chrome window, so it needs a local machine with a graphical desktop (macOS, Windows, or Linux with a display). If this session is running over SSH, in a container, or on a headless server, stop and tell the user to run it on their own computer instead.
2. **Python.** Check `python3 --version` is 3.10 or newer. If not, stop and say so.
3. **Environment.** If `.venv/` does not exist, create it with `python3 -m venv .venv`. Then run `.venv/bin/python -m pip install -r requirements.txt`. Use `.venv/bin/python` for every later command (on Windows, `.venv\Scripts\python`).
4. **Browser.** Run `.venv/bin/python -m patchright install chrome`. If Google Chrome is already installed it may say so and do nothing; that is fine. If it needs administrator rights, tell the user the exact command to run themselves.
5. **Offline checks.** Run `.venv/bin/python tests/test_index_ready.py` and `.venv/bin/python tests/test_refusal_guard.py`. Both should end with all checks passed.
6. **Data.** Run `.venv/bin/python toolkit/world_plan.py --list`. It should list the 40 personas in the repository's `data/`. If it lists none, the toolkit is not inside the repository or `MEMCTRL_DATA` points at the wrong folder; tell the user. Do not make up data. Setup can continue without it, but nothing can be run until it is there.
7. **Test account warning.** Before any browser opens, tell the user plainly: every run deletes all conversations, artifacts and memory on the signed-in account, and this cannot be undone, so they must sign in with a dedicated test account. Get an explicit yes.
8. **Sign in.** For each site, the user has to log in by hand; you cannot do it for them. Ask them to run this in their own terminal, from this directory, then log in to the test account in the Chrome window that opens and press Enter in the terminal:

       .venv/bin/python toolkit/run_world.py --site <site> --dry-run

   The login is saved in `.sessions/<site>/` and reused by every later run. `--dry-run` changes nothing on the account. If data is missing, the dry run has nothing to inspect; in that case signing in can wait until the data is in place.

Finish with a short summary: what is installed, whether data was found (how many personas), which sites are signed in, and the next command to run: `/run-benchmark <site>` in Claude Code, or the `runqueue.py` commands in the README.
