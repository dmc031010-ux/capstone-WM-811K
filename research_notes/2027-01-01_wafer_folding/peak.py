"""peak committed memory of this process, GB"""
import ctypes
from ctypes import wintypes


class C(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("n", wintypes.DWORD)] + [(k, ctypes.c_size_t) for k in ("PeakWS", "WS", "a", "b", "c", "d", "Commit", "PeakCommit")]


def peak():
    c = C(); c.cb = ctypes.sizeof(c)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = wintypes.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(k.GetCurrentProcess()), ctypes.byref(c), c.cb)
    return c.PeakCommit / 2 ** 30
