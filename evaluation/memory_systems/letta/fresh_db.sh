#!/usr/bin/env bash
# Replace Letta's database and bring the server back up ready to run.
# Step 1 of any Letta run, first or repeat; see ../METHODS.md (Letta).
#
#     bash evaluation/memory_systems/letta/fresh_db.sh
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
LETTA=${LETTA_BIN:-letta}
PY=${LETTA_CLIENT_PY:-python}
PORT=${LETTA_PORT:-8283}
HOME_DIR=${LETTA_DIR:-$HOME/.letta}
LOG=${LETTA_LOG_DIR:-$HOME_DIR/logs}
mkdir -p "$LOG"
say() { echo "[$(date '+%H:%M:%S')] $*"; }

stop_server() {
  /bin/ps -eo pid,args | command grep -F "letta server" | command grep -F "port $PORT" \
    | command grep -v grep | awk '{print $1}' | while read -r p; do kill "$p" 2>/dev/null; done
  sleep 8
}

wait_up() {
  for _ in $(seq 1 40); do
    [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/v1/agents/)" = "200" ] && return 0
    sleep 5
  done
  return 1
}

say "stopping runners and server"
# Match the module name (dots), not the path (slashes): this script's own command
# line contains evaluation/memory_systems/letta and must not match.
/bin/ps -eo pid,args | command grep -F "evaluation.memory_systems" | command grep -F "letta" \
  | command grep -v grep | awk '{print $1}' | while read -r p; do kill "$p" 2>/dev/null; done
sleep 5
stop_server

stamp=$(date +%m%d_%H%M)
mkdir -p "$HOME_DIR/old_$stamp"
mv "$HOME_DIR/sqlite.db" "$HOME_DIR/sqlite.db-wal" "$HOME_DIR/sqlite.db-shm" \
   "$HOME_DIR/old_$stamp/" 2>/dev/null
say "previous database kept at $HOME_DIR/old_$stamp"

# A provider captures its base URL when it is created and the REST API has no
# field to change it, so the embedding provider is registered while the server
# points at OpenAI, and the server is then put back on the agent model's route.
say "server up on OpenAI to register the embedding provider"
( LETTA_DIR="$HOME_DIR" \
  OPENAI_API_KEY="$(tr -d '\n' < "$ROOT/keys/openai_key.txt")" \
  OPENAI_BASE_URL="https://api.openai.com/v1" \
  "$LETTA" server --host 127.0.0.1 --port "$PORT" > "$LOG/bootstrap.log" 2>&1 ) &
wait_up || { say "server did not come up; see $LOG/bootstrap.log"; exit 1; }
curl -s -o /dev/null -w "  provider create: %{http_code}\n" \
  -X POST "http://127.0.0.1:$PORT/v1/providers/" -H "Content-Type: application/json" \
  -d "{\"name\":\"memoryctrl-openai\",\"provider_type\":\"openai\",\"api_key\":\"$(tr -d '\n' < "$ROOT/keys/openai_key.txt")\"}"
stop_server

say "server up on the agent model's route"
( LETTA_DIR="$HOME_DIR" \
  OPENAI_API_KEY="$(tr -d '\n' < "$ROOT/keys/openrouter_key.txt")" \
  OPENAI_BASE_URL="https://openrouter.ai/api/v1" \
  "$LETTA" server --host 127.0.0.1 --port "$PORT" > "$LOG/server.log" 2>&1 ) &
wait_up || { say "server did not come up; see $LOG/server.log"; exit 1; }

"$PY" -c "
import sqlite3
c = sqlite3.connect('$HOME_DIR/sqlite.db', timeout=60)
print('  journal_mode', c.execute('pragma journal_mode=WAL').fetchone()[0])
c.close()"
curl -s "http://127.0.0.1:$PORT/v1/models/embedding" | "$PY" -c "
import sys, json
ok = any(m['handle'] == 'memoryctrl-openai/text-embedding-3-small'
         for m in json.load(sys.stdin))
print('  embedding handle registered:', ok)
raise SystemExit(0 if ok else 1)" || { say "embedding provider missing; stopping"; exit 1; }
say "ready"
