# Architecture Decision Records

## ADR-001 — Independent RSRC package with a Rosolver adapter

**Status:** Accepted  
**Decision:** RSRC lives in its own `rsrc` package and talks to Rosolver through a narrow adapter. It does not import Rosolver internals into generators or evaluators, and it does not duplicate Rosolver mathematics.  
**Consequences:** Rosolver can evolve behind the adapter; RSRC can be tested with recorded tool results; capability gaps must fail explicitly.

## ADR-002 — Pydantic v2 as the canonical schema source

**Status:** Accepted  
**Decision:** Canonical records are Pydantic v2 models. JSON Schema files are generated from those models and checked in. Unknown fields are rejected.  
**Consequences:** One source of truth for runtime validation and portable contracts; schema changes are versioned and reviewed.

## ADR-003 — Local-first storage and information partitions

**Status:** Accepted  
**Decision:** Store YAML seeds, JSON canonical records, JSONL exports, Parquet observations, and SQLite metadata locally. Separate `public/`, `evaluation/`, and `restricted/` data roots.  
**Consequences:** No distributed database in v0.1; leakage is prevented by storage layout and loader policy; releases are files with manifests.

## ADR-004 — Rosolver MCP tool functions are the adapter substrate

**Status:** Accepted  
**Decision:** Prefer `rosolver.mcp.tools.tool_*` for adapter dispatch because it shares argument and result schemas with the MCP server. Fall back to documented Python APIs only where the tool surface is insufficient.  
**Consequences:** Python runs and MCP runs produce comparable evidence; adapter tests can exercise the same entry points used by agents; unsupported operations raise `CapabilityError`.

## ADR-005 — Split by equation family and generator lineage

**Status:** Accepted  
**Decision:** Dataset splits are assigned by canonical equation fingerprint and lineage ID, never by random experiment ID. Evaluation families are held out before generation.  
**Consequences:** Prevents the same law appearing in train and test under different parameter samples or noise configurations; requires stable fingerprints and lineage metadata from Sprint 1 onward.

## ADR-006 — Synthetic generation is the first post-setup deliverable

**Status:** Accepted  
**Decision:** After the Sprint 0 foundation and schema freeze, Sprint 1 delivers a working `rsrc generate` path that produces validated experiments. Contracts are built only as needed to support generation, then frozen. Training and adapter breadth follow the data.  
**Consequences:** The program is driven by generated, verified data rather than scaffolding; every later sprint must add a dataset delta.
