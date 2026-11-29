# nsys runs only (ENGINE_OVERLAY=this dir): the FoldBench worker ends with os._exit, which skips the C atexit handlers where nsys/CUPTI flush
# their buffers -> the end of the trace is lost. Here os._exit first syncs the GPU, then calls libc exit (C atexit runs, Python finalisation not).
import ctypes
import os

_real = os._exit


def _exit_flush(code):
    try:
        import sys
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
            sys.modules["torch"].cuda.synchronize()
        ctypes.CDLL(None).exit(int(code))
    except Exception:
        pass
    _real(code)


os._exit = _exit_flush
