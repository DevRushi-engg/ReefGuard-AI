# Starter pack verification
- Original five files copied locally for reference; keep private.
- Nine numbered Markdown specifications, AGENTS.md, status ledger, five phased prompts, environment example and three runnable smoke entry points included.
- Python source syntax checked with `python -m compileall -q experiments tests`.
- `python -m unittest discover -s tests -v`: 7 standard-library tests passed (synthetic parser fixtures only).
- Model/data source pages and NOAA endpoint forms checked through web research; exact sources in docs/03 and docs/05. SegFormer raw config fetch was not accessible through web inspection; verify config locally before deriving masks/allowlist.
- No actual model weights or datasets bundled. No real-image inference or full application tested here. Live network data fetch on target machine remains mandatory; this archive must not be represented as a finished prototype.
- Initial dependency ranges are not tested lockfiles; resolve and freeze after POC. No guaranteed latency or accuracy.
