"""Ask Windows not to run this process in battery-saving mode. Does nothing on other systems.

Windows 11 can hold background programs to its slow cores, which made training about ten times slower
on a laptop. The request covers this process only and ends with it.
"""
import sys


def full_speed() -> bool:
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("version", wintypes.ULONG), ("control", wintypes.ULONG), ("state", wintypes.ULONG)]

    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = State(1, 1, 0)  # version 1, control execution speed, throttling off
    return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))
