# tagmeme

Deterministic stylometric prose diagnostics, directional contrast scoring, and a read-only MCP stdio server.

## Why tagmeme

When prose reads mechanically or drifts away from a target voice, asking another language model to judge it produces vague critiques that change between runs and often focus on surface punctuation instead of sentence structure. `tagmeme` measures a draft directly from its spaCy dependency tree and surface tokens against a fitted contrast profile, producing deterministic metrics, exact sentence locations, and anti-gaming referee checks in a few milliseconds with zero LLM calls.

## How it works

1. **Hierarchical prose IR (`tagmeme.ir`)**: Strips YAML frontmatter, fenced code blocks, Markdown headings, tables, and HTML comments, then parses remaining prose with `spacy` (`en_core_web_sm`) into immutable `DocumentIR`, `ParagraphNode`, `SentenceNode`, and `TokenSpan` trees.
2. **Closed-form feature extraction (`tagmeme.features`)**: Computes 14 interpretable features split into two groups, each paired with one-based sentence indices:
   - **Structural (9)**: `sentence_length_mean`, `sentence_length_std`, `paragraph_length_mean`, `clause_density`, `dependency_depth_mean`, `subject_opening_ratio`, `logical_connective_rate`, `nominalization_rate`, and `concrete_referent_rate`.
   - **Surface (5)**: `em_dash_rate`, `semicolon_rate`, `colon_rate`, `expletive_opener_rate`, and `trailing_which_rate`.
3. **Directional voice profiles (`tagmeme.profile`)**: Fits pooled z-score parameters, within-group Cohen's $d$, two-sided Welch $t$-test $p$-values, a unit directional axis from contrast centroid to target centroid, and leave-one-out $k$-NN target reference distances. Serialized profile JSON files store only numeric summary statistics and standardized vectors, never raw prose.
4. **Directional scoring and referee (`tagmeme.scoring`)**:
   - **Burrows's Delta**: mean absolute $z$-score distance from the target centroid (Burrows, 2002).
   - **Cosine Delta**: cosine distance $1 - \cos(z_{\text{draft}}, z_{\text{target}})$ (Evert et al., 2017).
   - **Directional axis**: projection $z_{\text{draft}} \cdot \hat{u}$ and normalized position (`0.0` at contrast centroid, `1.0` at target centroid).
   - **Foregrounding**: suppresses non-separating features ($|d| < 0.5$) and deviations moving toward the target voice, ranking only features drifting toward the contrast corpus by $|\Delta z| \cdot |d|$.
   - **Anti-gaming referee**: flags `variance_collapsed`, `flattened_to_mean`, `over_corrected`, `surface_only`, and `insufficient_change` when a draft or revision games surface markers or flattens natural cadence.

## Quickstart

Install dependencies (including the pinned `en_core_web_sm` wheel) with `uv`:

```bash
uv sync
```

Inspect all 14 features of a draft:

```bash
uv run tagmeme inspect examples/heldout_contrast.md
```

Score a draft against the bundled synthetic demo profile (`profiles/technical-demo.json`, fitted from `examples/target/` and `examples/contrast/`):

```bash
uv run tagmeme score --profile profiles/technical-demo.json examples/heldout_contrast.md
```

Compare a revision against an earlier draft to run the revision referee (`surface_only`, `insufficient_change`):

```bash
uv run tagmeme score --profile profiles/technical-demo.json revised.md --prior original.md --json
```

Fit a profile on your own target and contrast directories:

```bash
uv run tagmeme fit \
  --name my-voice \
  --target path/to/target_docs \
  --contrast path/to/contrast_docs \
  --output profiles/my-voice.json
```

## Read-only MCP server

`tagmeme-mcp` exposes three strictly read-only, local tools over stdio (`read_only_hint=True`, `destructive_hint=False`, `open_world_hint=False`):

- `list_profiles`: lists available `*.json` voice profiles in the configured directory along with document counts and top separating features.
- `inspect_features(text)`: returns all 14 structural and surface features with one-based sentence indices.
- `score_draft(text, profile, prior_text=None, effect_threshold=0.5)`: scores a draft against a named profile inside the profiles directory (rejecting path traversal) and returns structured metrics, ranked deviations, and referee warnings.

Example MCP client configuration:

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

## Measured performance

On the synthetic benchmark suite in `tests/conftest.py` (5 target and 5 contrast documents for fitting, 3 held-out target and 3 held-out contrast documents for evaluation):

- **Held-out directional separation**: AUROC `1.00` (all held-out target drafts project strictly above all held-out contrast drafts, matching or beating the unweighted raw-feature Euclidean baseline).
- **Demo profile smoke check (`profiles/technical-demo.json`)**: `examples/heldout_target.md` scores `Burrows's Delta = 0.532`, `Cosine Delta = 0.381`, `axis_position = 0.82`; `examples/heldout_contrast.md` scores `Burrows's Delta = 1.788`, `Cosine Delta = 1.923`, `axis_position = -0.07`.
- **Warm scoring latency**: ~4.1 ms per draft on Apple Silicon (`en_core_web_sm`).

## Development

Run the full verification suite:

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uv run pytest -W error
```

## License

MIT. See [LICENSE](LICENSE).
