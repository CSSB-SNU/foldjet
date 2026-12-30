## Summary
- Briefly describe what changed and why.

## Verification
- [ ] `ruff check src tests tools scripts`
- [ ] `ruff format --check src tests tools scripts`
- [ ] Public API `pyright` (0 errors)
- [ ] `pytest tests -m 'not checkpoints' -q` (on a compute node / CI)
- [ ] Docs and `--help` text updated if CLI or public API changed
