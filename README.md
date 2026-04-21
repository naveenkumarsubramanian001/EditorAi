# Image Editor AI

Modular, local-first AI image editing system built around a validated node graph.

This repository has moved beyond an initial scaffold. The architecture is now wired end-to-end, and the planner is the most mature subsystem. Other modules are integrated and functional, but still being refined for robustness and production quality.

## Current Development Focus

The immediate focus is the planner stack.

- Planner is near completion in terms of architecture and behavior.
- Perception, segmentation quality, and enhancement realism are functional but not yet at final quality/performance targets.
- Some tests and schema expectations are still being aligned as the planner schema evolved.

## Architecture (Current)

The system supports three orchestration modes:

- `classic`: direct retry-based pipeline orchestration.
- `langgraph`: graph-orchestrated stages with explicit state transitions and retry routing.
- `agent`: tool-driven orchestration that dynamically selects pipeline tools.

Core stage flow:

1. Input validation and safety pre-checks
2. Vision transcript generation
3. Planner creates schema-validated `GraphSpec`
4. Segmentation and mask-tree construction
5. Node graph execution (serial + parallel ops)
6. Enhancement stage
7. Discriminator quality scoring and retry routing
8. Output writing and debug artifact export

Primary orchestrator implementation:

- `image_editor_ai/orchestrator/langgraph_pipeline.py`

Tool-mode orchestration wrapper:

- `image_editor_ai/orchestrator/langchain_tools.py`
- `image_editor_ai/orchestrator/agent_mode.py`

## Planner Deep Dive (Near-Finished Module)

Planner implementation:

- `image_editor_ai/planner/planner.py`

### What is already done

1. Rich planner input contract
- `PlannerInput` supports prompt + transcript + structured context + image stats + interrogation result + available labels.

2. Two-stage reasoning design
- Stage 1: analysis (`EditingStrategy`) with quality/risk reasoning.
- Stage 2: structured semantic plan generation in strict JSON schema.

3. Strict schema validation before execution
- Planner output is validated through `EditGraphSchemaValidator`.
- Invalid plans are rejected before graph execution.

4. Graph conversion and metadata traceability
- Planner output is converted to `GraphSpec` stages and operations.
- Metadata stores prompt, transcript, strategy, semantic plan, and structured context for debugging and reproducibility.

5. Segmentation-aware targeting with fallback
- Segment targets are normalized and priority-ordered.
- Invalid/unavailable labels are remapped to safe fallbacks (`global` or highest-priority available label).

6. Refinement loop path is in place
- `refine_plan()` consumes discriminator feedback and attempts conservative plan correction.
- Refined graph is validated again before acceptance.

7. Style preset detection integrated
- Prompt keywords trigger controlled style parameter bundles.
- Style presets are bounded by safe parameter ranges.

8. Prompt conflict guard integrated in pipeline safety stage
- Conflicts like brighten + darken are detected and resolved with weighted compromise logic.

### Important planner caveats (known, not hidden)

1. Planner depends on a working local backend
- Planner currently expects an operational Ollama or llama.cpp backend for full plan generation.
- If backend output is invalid/unavailable, planner can fail rather than silently degrade in strict paths.

2. `from_graph_spec()` is intentionally lossy
- Reverse mapping from generic graph to advanced semantic reasoning format is a safe minimal fallback.
- It is not a perfect semantic roundtrip yet.

3. Label availability is conservative in some paths
- Some orchestrator tool paths still pass only `global` labels, limiting segment-level precision until full label handoff is complete.

4. Test/schema migration still in progress
- Planner and schema tests exist and cover core behavior, but parts of the suite still reflect older payload assumptions.

## What Has Been Done So Far

### Completed foundations

- Node registry and node graph executor are in place.
- LangGraph pipeline state machine is implemented with retry routing.
- Safety system includes input validation, image quality guard, prompt guard, segmentation guard, and edit budget enforcement.
- Segmentation pipeline includes mask classification, tree building, pruning, overlap resolution, and subject remapping hooks.
- API and CLI entrypoints exist for local runs.

### Planner-specific progress

- Structured planner input model completed.
- Strategy + semantic planning flow implemented.
- Schema validator integrated into planner and orchestrators.
- Segment-priority remapping logic implemented.
- Refinement interface and validation loop implemented.
- Planner metadata emission implemented for trace/debug.

### Perception-specific progress

- Vision transcript extraction with VLM-first path and fallback heuristics.
- Visual interrogation agent for targeted scene QA.
- Structured context builder combining transcript/interrogation/stats/labels.
- Scene graph builder integration path added.

## Module Maturity Snapshot

- Planner: near-finished architecture, active hardening and model-output stabilization.
- Orchestrator (classic/langgraph/agent): integrated and usable, ongoing reliability tuning.
- Safety guards: strong baseline implemented, threshold tuning still needed for broader image distributions.
- Segmentation: full pipeline structure exists, precision and confidence behavior still being tuned.
- Enhancer/discriminator: integrated in loop, quality realism calibration still in progress.
- API/server: functional for local workflows, not yet production-hardened.

## Verified Planner-Oriented Tests (Current)

Planner and related tests currently included:

- `tests/test_planner_refinement.py`
- `tests/test_planner_structured_reasoning.py`
- `tests/test_prompt_guard.py`
- `tests/test_style_presets.py`
- `tests/test_langgraph_safety_stage_integration.py`

Note: Some schema tests still require alignment with the latest advanced planner schema.

## Quick Start

1. Install dependencies

```bash
pip install -r requirements.txt
```

2. Run environment check

```bash
python main.py --env_check
```

3. Run LangGraph mode (recommended for current architecture)

```bash
python main.py \
   --mode langgraph \
   --image_path path/to/image.jpg \
   --prompt "make it look vintage, blur background, brighten face" \
   --output_dir outputs \
   --debug
```

4. Optional API mode

```bash
python main.py --serve --host 0.0.0.0 --port 8000
```

## Near-Term Plan

1. Finish planner hardening
- Stabilize local LLM output reliability and fallback policies.
- Improve semantic roundtrip and refinement confidence.

2. Complete label-aware planner handoff
- Ensure full segmentation labels are consistently available to planning in all orchestrator paths.

3. Tighten test alignment
- Update outdated schema tests and expand planner regression coverage.

4. Raise quality ceiling in downstream modules
- Segmentation confidence calibration.
- Enhancer realism and artifact suppression tuning.
- Discriminator feedback quality and retry policy tuning.
