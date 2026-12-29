"""Every CUDA-graph capture of FoldJet goes through ``foldjet.models.execution.capture_graph`` / ``make_graphed``.

The helper applies ``own_cublas_workspace`` (``torch.cuda.graph`` entry runs ``empty_cache``, which frees torch's per-stream cuBLAS workspace that
an earlier graph's split-K GEMMs still write to), ``capture_error_mode="thread_local"`` and graph-safe autocast for the backward capture. A site
that builds ``CUDAGraph()`` / enters ``torch.cuda.graph`` / calls ``make_graphed_callables`` itself skips them.
"""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "foldjet"

CAPTURE = re.compile(
    r"CUDAGraph\(|torch\.cuda\.graph\(|(?<![\w.])graph\(\s*\w+\s*,\s*(?:pool|stream|capture_error_mode)"
    r"|make_graphed_callables\(|from torch\.cuda import[^\n]*\bgraph\b|cuda_graph\.graph\("
)

#: path (relative to src/foldjet) -> why it may capture on its own
ALLOWED = {
    "models/execution.py": "the helper module itself (capture_graph, make_graphed, new_graph)",
}


def _code(line: str) -> str:
    return line.split("#", 1)[0]


def test_no_capture_outside_the_helper():
    found = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        if rel in ALLOWED or "__pycache__" in path.parts:
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            code = _code(line)
            if (
                CAPTURE.search(code)
                and '"""' not in code
                and not code.lstrip().startswith(("*", ":", "`"))
            ):
                found.append(f"{rel}:{number}: {line.strip()}")
    assert not found, (
        "CUDA graph captured outside models.execution.capture_graph:\n"
        + "\n".join(found)
    )


def test_the_allow_list_is_not_stale():
    for rel in ALLOWED:
        assert (SRC / rel).is_file(), rel
        assert CAPTURE.search((SRC / rel).read_text()), (
            f"{rel} no longer captures: drop it from ALLOWED"
        )


def test_the_helper_always_owns_the_cublas_workspace():
    text = (SRC / "models" / "execution.py").read_text()
    body = text.split("def capture_graph", 1)[1].split("\ndef make_graphed", 1)[0]
    assert "own_cublas_workspace()" in body
    assert 'capture_error_mode: str = "thread_local"' in body
    assert (
        "own_cublas_workspace()"
        in text.split("def make_graphed", 1)[1].split("\nclass ", 1)[0]
    )
