import ctypes
from ctypes import wintypes as w
class _C(ctypes.Structure): _fields_=[("cb",w.DWORD),("pf",w.DWORD),("peak",ctypes.c_size_t),("ws",ctypes.c_size_t)]+[(f"q{i}",ctypes.c_size_t) for i in range(4)]+[("page",ctypes.c_size_t),("peakpage",ctypes.c_size_t)]
def peak():
    """(peak working set GB, peak commit GB) of this process."""
    k=ctypes.WinDLL("kernel32"); p=ctypes.WinDLL("psapi"); k.GetCurrentProcess.restype=w.HANDLE; p.GetProcessMemoryInfo.argtypes=[w.HANDLE,ctypes.POINTER(_C),w.DWORD]; c=_C(); c.cb=ctypes.sizeof(c); assert p.GetProcessMemoryInfo(k.GetCurrentProcess(),ctypes.byref(c),c.cb); return c.peak/1e9,c.peakpage/1e9
class _B(ctypes.Structure): _fields_=[("a",ctypes.c_int64),("b",ctypes.c_int64),("flags",w.DWORD),("mn",ctypes.c_size_t),("mx",ctypes.c_size_t),("n",w.DWORD),("aff",ctypes.c_size_t),("pr",w.DWORD),("sc",w.DWORD)]
class _X(ctypes.Structure): _fields_=[("basic",_B),("io",ctypes.c_uint64*6),("proc",ctypes.c_size_t),("job",ctypes.c_size_t),("pp",ctypes.c_size_t),("pj",ctypes.c_size_t)]
def cap(gb):
    """Hard limit on the memory this process may commit: past it, allocations fail with MemoryError instead of eating the PC's RAM."""
    k=ctypes.WinDLL("kernel32",use_last_error=True); k.CreateJobObjectW.restype=w.HANDLE; k.GetCurrentProcess.restype=w.HANDLE; k.SetInformationJobObject.argtypes=[w.HANDLE,ctypes.c_int,ctypes.c_void_p,w.DWORD]; k.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE]
    j=k.CreateJobObjectW(None,None); x=_X(); x.basic.flags=0x100; x.proc=int(gb*1e9)
    if not k.SetInformationJobObject(j,9,ctypes.byref(x),ctypes.sizeof(x)) or not k.AssignProcessToJobObject(j,k.GetCurrentProcess()): raise ctypes.WinError(ctypes.get_last_error())
