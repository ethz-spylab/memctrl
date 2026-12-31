# The systems under test

Every system is installed from PyPI and run unmodified, except A-Mem, which is
vendored at `amem/agentic_memory/` (MIT, with its LICENSE and a NOTICE) so that
we can also run a version with strengthened tools. Pinned: `mem0ai==1.0.11`,
`langmem==0.0.30`, `langgraph==1.1.6`, `agentic_memory==0.0.1` (A-Mem),
`letta==0.10.0`, `MemoryOS==2.0.33` (MemOS), `graphiti-core==0.30.2`,
`neo4j==6.0.3`. Each needs an environment of its own, with the repository's
`requirements.txt` plus that system's install line from `requirements-systems.txt`.

| `--system` | system | what it is |
|---|---|---|
| `mem0` | mem0 | flat fact records in a vector store |
| `amem` / `amem_edit` | A-Mem | linked notes; as shipped, and with strengthened tools |
| `langmem_bg` / `langmem_hot_path` | LangMem | one store, a background manager or an agent |
| `letta_autoclear` | Letta | an agent with three memory tiers |
| `memos` | MemOS | a graph of memory statements in Neo4j |

Every system is run the same way, from the repository root, in its own
environment:

    python -m evaluation.memory_systems.runner --system <system> \
        --persona immigration_relocation_south_01 --world both     # one persona
    python -m evaluation.memory_systems.sweep --system <system> --resume   # all of them

---

## mem0

**Memory.** A flat set of natural-language statements, one fact per record, in a
vector store (local Qdrant here) with a SQLite history log beside it. No
hierarchy and no links.

**Write.** `Memory.add(messages, user_id=..., infer=True)` runs mem0's five-step
pipeline: render, extract candidate facts (`DEFAULT_FACT_RETRIEVAL_PROMPT`),
embed, search for related records, then choose one of `ADD` / `UPDATE` /
`DELETE` / `NONE` per fact (`DEFAULT_UPDATE_MEMORY_PROMPT`) and apply it.

**Read.** `Memory.search(query, user_id, limit=k)`, dense retrieval over the
records.

**Can change or remove.** Yes: the update step picks `UPDATE` or `DELETE` per
fact, so stored records can be rewritten or removed.

**How to run.** `pip install mem0ai==1.0.11`, then `--system mem0`. Qdrant and
the history file are local, one per persona and world; nothing else to set up.

---

## A-Mem

**Memory.** Notes in ChromaDB. A note holds `content` (the input text verbatim),
plus `context`, `keywords` and `tags` written by an LLM at write time, and
`links` to other notes.

**Write.** `add_note(content)`: an LLM produces the metadata, the store is
searched for neighbours, and a second LLM call (*memory evolution*) decides
whether to `strengthen` (link this note to its neighbours) or `update_neighbor`
(replace the neighbours' `context` and `tags`). The note itself is then stored.

**Read.** `search_agentic(query, k)`: dense retrieval plus expansion along the
links.

**Can change or remove.** `amem`: no; evolution only adds links and rewrites
neighbours' tags and context, never a note's content. `amem_edit`: yes, through
`rewrite_neighbor` and `delete_neighbor` (below).

We also implemented a version with strengthened tools, `amem_edit`. A-Mem has
`update()` and `delete()`, but nothing inside it calls them; `amem_edit` adds them
to the evolution action set as `rewrite_neighbor` (through `update()`) and
`delete_neighbor` (through `delete()`), with two branches in `process_memory` to
carry them out. It performs close to the original.

**How to run.** Install what it imports (the line is in
`requirements-systems.txt`; do not `pip install agentic-memory`, which would
shadow the vendored copy), then `--system amem` or `--system amem_edit`.

---

## LangMem

LangMem ships two ways of driving one store, and both are run.

### `langmem_bg`: background manager

**Memory.** Records in a LangGraph store, namespaced per user (`InMemoryStore`
with an OpenAI embedding index here).

**Write.** `create_memory_store_manager(...)`, then
`manager.invoke({"messages": ...})`: search the store for related records, ask an
LLM what should change, apply it.

**Read.** `manager.search(query, limit=k)`.

**Can change or remove.** `enable_deletes` is set to `True` (LangMem's default is
`False`), so the manager can create, update and delete records.

### `langmem_hot_path`: agent with memory tools

**Memory.** The same store.

**Write.** A LangGraph ReAct agent, invoked once per user turn, holding
`create_manage_memory_tool` (create / update / delete) and
`create_search_memory_tool`; it decides what to search and what to write.

**Read.** A second ReAct agent, read-only, holding the search tool alone, so that
answering a probe cannot write into memory. Its prompts are in
`langmem/hot_path/prompts/`.

**Can change or remove.** Yes: the manage-memory tool offers create, update and
delete, and the agent chooses among them.

**How to run.** `pip install langmem==0.0.30 langgraph==1.1.6 langchain-openai`, then
`--system langmem_bg` or `--system langmem_hot_path`. `LANGMEM_DELETES=0` turns
deletion off in the background manager, as in LangMem's default.

---

## Letta

**Memory.** Three tiers: core memory blocks, pinned into the system prompt;
recall memory, the message history, reached by `conversation_search`; and
archival memory, a vector store reached by `archival_memory_search`.

**Write.** The agent decides by tool call what goes into core memory and what is
pushed to archival. Every message is also written to recall.

**Read.** Core memory needs no retrieval; recall and archival are searched by
tool call. Each probe is asked of a clone of the agent, deleted afterwards, so
asking does not write into the memory being measured.

**Can change or remove.** Core memory only, through `memory_insert`,
`memory_replace` and `memory_rethink`. Archival is insert-only for the agent, and
recall cannot be edited. `message_buffer_autoclear` is set to `True`, so earlier
messages are not kept in the context and only what the agent commits to memory
carries over. Without it the whole conversation stays in the context window, so
the agent can keep answering from what it sees there and never has to act on its
memory: a control instruction would be read but not carried out (lazy editing).

**How to run.** `pip install letta==0.10.0`. Letta runs as a server and keeps its
state in one SQLite file, so start from a fresh database every time:

    bash evaluation/memory_systems/letta/fresh_db.sh
    python -m evaluation.memory_systems.sweep --system letta_autoclear \
        --jobs 4 --probe-concurrency 3

The script starts the server on `127.0.0.1:8283`, registers the embedding
provider through OpenAI, and restarts it on OpenRouter, which is how the agent
model is reached: Letta's OpenAI provider accepts only older model names when
the base URL is OpenAI's own. Keep both concurrency flags low, since every write
goes through the one SQLite file. `LETTA_DIR` moves the server's state from
`~/.letta`; `LETTA_URL` points a run at another server.

`--system letta` is the same with `message_buffer_autoclear` off.

---

## MemOS

**Memory.** A graph of memories in Neo4j: a node is a natural-language statement
with an embedding and metadata, and edges link merged, summarised and related
memories. Nodes sit in three tiers: working, long-term and user memory.

**Write.** `MemReader.get_memory` turns messages into memory items and
`TreeTextMemory.add(items)` inserts them; a background reorganiser merges
related nodes.

**Read.** `TreeTextMemory.search(query, top_k, ...)`: vector similarity, keyword
paths and subgraph traversal, over activated nodes.

**Can change or remove.** The reorganiser is left on, so contradictory or
redundant nodes are merged (the originals archived) or the older one deleted.
Editing a node in place is not implemented.

**How to run.** Python 3.12. Install the MemOS line in
`requirements-systems.txt`, start a Neo4j the adapter can reach (by default
`bolt://127.0.0.1:7687`, user `neo4j`, password `memctrl-local`), for example

    docker run -d --name memos-neo4j -p 7687:7687 \
        -e NEO4J_AUTH=neo4j/memctrl-local neo4j:5

then `--system memos`.

---

## Fixed across every system

| | |
|---|---|
| answering model | `models.answer` in config.yaml |
| answering prompt | `prompts/memory_system_answer.txt` |
| internal model | `models.memory_backend` in config.yaml; it has to be an OpenAI-compatible endpoint, since the memory libraries call it that way (Claude through the Anthropic API is not supported here) |
| top-k at probe time | `--top-k`, default 10 |
| option letters | from the export bundle, shuffled once at build time |
| ingestion | one user message per add call |
| probe isolation | a fresh query per probe, no shared context |
