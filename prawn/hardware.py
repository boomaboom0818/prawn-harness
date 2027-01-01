"""Read Windows memory availability. Missing GPU telemetry falls back to CPU."""
import ctypes as c
import uuid


def available_ram():
    import sys
    if sys.platform == "darwin":
        lib = c.CDLL("/usr/lib/libSystem.B.dylib")
        lib.os_proc_available_memory.restype = c.c_uint64
        return lib.os_proc_available_memory()
    class Memory(c.Structure):
        _fields_ = [("length", c.c_uint), ("load", c.c_uint), ("total", c.c_uint64),
                    ("available", c.c_uint64), ("rest", c.c_uint64 * 5)]
    info = Memory()
    info.length = c.sizeof(info)
    if not c.windll.kernel32.GlobalMemoryStatusEx(c.byref(info)):
        raise OSError("Cannot read available RAM")
    return info.available


def available_gpu():
    # DXGI adapter 0 only. Cap dedicated memory at the local process budget.
    ptr = c.c_void_p
    def call(obj, slot, *types):
        table = c.cast(obj, c.POINTER(c.POINTER(ptr))).contents
        return c.WINFUNCTYPE(c.c_long, ptr, *types)(table[slot])

    def iid(value):
        return c.create_string_buffer(uuid.UUID(value).bytes_le)

    class Desc(c.Structure):
        _fields_ = [("name", c.c_wchar * 128), ("ids", c.c_uint * 4),
                    ("dedicated", c.c_size_t), ("other", c.c_size_t * 2), ("luid", c.c_byte * 8)]

    factory, adapter, device = ptr(), ptr(), ptr()
    try:
        if c.windll.dxgi.CreateDXGIFactory(iid("7b7166ec-21c7-44ae-b21a-c9ae321ae369"), c.byref(factory)):
            return 0
        if call(factory, 7, c.c_uint, ptr)(factory, 0, c.byref(adapter)):
            return 0
        desc = Desc()
        if call(adapter, 8, ptr)(adapter, c.byref(desc)):
            return 0
        if call(adapter, 0, ptr, ptr)(adapter, iid("645967a4-1392-4310-a798-8053ce3e93fd"), c.byref(device)):
            return 0
        info = (c.c_uint64 * 4)()
        if call(device, 14, c.c_uint, c.c_uint, ptr)(device, 0, 0, info):
            return 0
        return max(0, min(desc.dedicated, info[0] - info[1]))
    except (OSError, AttributeError):
        return 0
    finally:
        for obj in (device, adapter, factory):
            if obj:
                call(obj, 2)(obj)
