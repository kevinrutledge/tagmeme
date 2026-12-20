# tagmeme

Deterministic stylometric prose diagnostics, directional contrast scoring, and a read-only MCP stdio server running in ~4.1 ms per draft with zero LLM calls.

---

## 1. The Problem (Whiteboard First)

When technical prose reads stiff or flat, asking a language model to critique it gives vague advice that changes between runs. Meanwhile, simple punctuation bans ("delete every em dash") are easy to game: stripping punctuation makes a surface linter turn green while abstract noun chains, missing concrete numbers, and uniform sentence rhythm stay broken.

```mermaid
flowchart LR
    A["Markdown Draft"] --> B["Typed spaCy IR\nStrip code, tables,\nheadings"]
    B --> C["14 Closed-Form Features\n9 Structural | 5 Surface\nwith sentence indices"]
    C --> D["Directional Scoring\nBurrows's Delta, Cosine Delta,\nContrast-to-Target Axis"]
    D --> E["Anti-Gaming Referee\nFlags surface_only edits &\ncadence collapse via CLI / MCP"]
```

---

## 2. Simplify (Baseline First)

Instead of scoring prose with another opaque model, `tagmeme` compares a draft directly against a fitted **target vs contrast** voice profile using standardized z-scores:

1. **Separate structure from surface:** Track nine structural measures (sentence-length spread, clause density, dependency depth, logical connectives, abstract nominalizations, concrete anchors) separately from five surface punctuation habits (em dashes, semicolons, colons, expletive openers, trailing `, which` clauses).
2. **Project onto one directional axis:** Map every draft between `0.0` (contrast centroid) and `1.0` (target centroid) alongside Burrows's Delta and Cosine Delta, then foreground only the features pulling away from the target voice.

---

## 3. Presentable Evidence

<p align="center">
  <img src="docs/figures/directional-axis-and-referee.svg" alt="Tagmeme directional contrast axis separation and structural vs. surface feature means" width="820" />
  <br />
  <em>Fig. 1. Held-out target vs. contrast projection along the directional stylometric axis (left) and standardized z-score separation across structural and surface features (right).</em>
</p>

Measured on the bundled synthetic benchmark (`profiles/technical-demo.json`, fitted on 5 target + 5 contrast drafts and checked on held-out drafts):

| Check | Measured Result | What It Means |
| --- | ---: | --- |
| Held-out directional separation | **1.00 AUROC** | Every held-out target draft projects strictly above every held-out contrast draft |
| Held-out target vs contrast axis | **+0.82** vs **-0.07** | Target lands near `1.0` (`Burrows 0.532`, `Cosine 0.381`) while contrast lands near `0.0` (`1.788`, `1.923`) |
| Warm scoring latency | **~4.1 ms / draft** | Fast enough to run on every save or edit with zero API cost (`en_core_web_sm`) |
| Revision referee | **5 deterministic checks** | Flags `surface_only`, `variance_collapsed`, `flattened_to_mean`, `over_corrected`, `insufficient_change` |

---

## 4. Expound & Collaborate (Failure Modes & Where to Zoom In)

- **Anti-gaming revision checks:** Passing `--prior original.md` compares structural vs surface movement separately, catching edits that delete dashes while leaving nominalizations untouched.
- **Numerical hygiene under strict warnings:** Computing Welch-Satterthwaite statistics directly with an explicit variance floor eliminated SciPy cancellation warnings on constant punctuation columns so the suite passes under `pytest -W error` ([src/tagmeme/profile.py](src/tagmeme/profile.py)).
- **Read-only MCP security boundary:** `tagmeme-mcp` exposes three strictly local, read-only tools (`list_profiles`, `inspect_features`, `score_draft`) with `read_only_hint=True` and path-traversal validation ([src/tagmeme/mcp_server.py](src/tagmeme/mcp_server.py)).
- **Zoom in together:**
  - Interactive browser analyzer (live surface-only referee): [krutledge.com/apps/tagmeme/](https://krutledge.com/apps/tagmeme/)
  - Document IR and 14 feature extractors: [src/tagmeme/ir.py](src/tagmeme/ir.py) · [src/tagmeme/features.py](src/tagmeme/features.py)
  - Directional scoring and referee rules: [src/tagmeme/scoring.py](src/tagmeme/scoring.py)

---

## Quickstart & MCP Setup

```bash
uv sync
uv run tagmeme inspect examples/heldout_contrast.md
uv run tagmeme score --profile profiles/technical-demo.json examples/heldout_contrast.md
uv run tagmeme score --profile profiles/technical-demo.json revised.md --prior original.md --json
```

Read-only MCP stdio configuration:

```json
{
  "mcpServers": {
    "tagmeme": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/tagmeme", "tagmeme-mcp", "--profiles-dir", "/path/to/tagmeme/profiles"]
    }
  }
}
```

## Verification

```bash
uv run python scripts/render_figure.py
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uv run pytest -W error
```

## License

MIT. See [LICENSE](LICENSE).
