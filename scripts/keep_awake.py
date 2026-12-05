"""Keep Windows out of (Modern) Standby while training runs. Does not touch any computation.

Standby throttled the LR sweep to ~55 tok/s (Kernel-Power 506/507 events, 2026-12-05). Holding
ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED stops idle-timeout standby (the display stays on; closing
the lid or pressing the power button still sleeps). The request ends when this process exits.

    python scripts/keep_awake.py --pid 1234     # hold until process 1234 exits
    from keep_awake import awake; with awake(): ...
"""
import argparse
import contextlib
import ctypes
import sys
import time

ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002


@contextlib.contextmanager
def awake():
    if sys.platform != "win32":
        yield
        return
    k = ctypes.windll.kernel32
    k.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
    try:
        yield
    finally:
        k.SetThreadExecutionState(ES_CONTINUOUS)


def alive(pid: int) -> bool:
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return code.value == 259  # STILL_ACTIVE


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    a = ap.parse_args()
    with awake():
        while alive(a.pid):
            time.sleep(30)
