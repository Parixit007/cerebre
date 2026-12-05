"""Read Apple Silicon die temperatures without sudo (IOKit HID temperature sensors via ctypes).

The PMU "tdie" sensors report SoC die temperatures in °C. Values below 0 are unused sensors.
Returns None if the sensors are unavailable (e.g. not on a Mac), so callers must handle that.
"""
from __future__ import annotations

import ctypes
import ctypes.util

_vp = ctypes.c_void_p
_UTF8 = 0x08000100
_TEMPERATURE_EVENT = 15


class DieTemperature:
    def __init__(self):
        self.ok = False
        try:
            self._setup()
            self.ok = self.read() is not None
        except Exception:
            self.ok = False

    def _setup(self):
        cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
        iok = ctypes.CDLL(ctypes.util.find_library("IOKit"))
        cf.CFStringCreateWithCString.restype = _vp
        cf.CFStringCreateWithCString.argtypes = [_vp, ctypes.c_char_p, ctypes.c_uint32]
        cf.CFNumberCreate.restype = _vp
        cf.CFNumberCreate.argtypes = [_vp, ctypes.c_int, _vp]
        cf.CFDictionaryCreate.restype = _vp
        cf.CFDictionaryCreate.argtypes = [_vp, _vp, _vp, ctypes.c_long, _vp, _vp]
        cf.CFArrayGetCount.restype = ctypes.c_long
        cf.CFArrayGetCount.argtypes = [_vp]
        cf.CFArrayGetValueAtIndex.restype = _vp
        cf.CFArrayGetValueAtIndex.argtypes = [_vp, ctypes.c_long]
        cf.CFStringGetCString.restype = ctypes.c_bool
        cf.CFStringGetCString.argtypes = [_vp, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        cf.CFRelease.argtypes = [_vp]
        iok.IOHIDEventSystemClientCreate.restype = _vp
        iok.IOHIDEventSystemClientCreate.argtypes = [_vp]
        iok.IOHIDEventSystemClientSetMatching.argtypes = [_vp, _vp]
        iok.IOHIDEventSystemClientCopyServices.restype = _vp
        iok.IOHIDEventSystemClientCopyServices.argtypes = [_vp]
        iok.IOHIDServiceClientCopyProperty.restype = _vp
        iok.IOHIDServiceClientCopyProperty.argtypes = [_vp, _vp]
        iok.IOHIDServiceClientCopyEvent.restype = _vp
        iok.IOHIDServiceClientCopyEvent.argtypes = [_vp, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64]
        iok.IOHIDEventGetFloatValue.restype = ctypes.c_double
        iok.IOHIDEventGetFloatValue.argtypes = [_vp, ctypes.c_int32]
        self.cf, self.iok = cf, iok

        def cfstr(x):
            return cf.CFStringCreateWithCString(None, x.encode(), _UTF8)

        def cfnum(v):
            c = ctypes.c_int32(v)
            return cf.CFNumberCreate(None, 3, ctypes.byref(c))

        keys = (_vp * 2)(cfstr("PrimaryUsagePage"), cfstr("PrimaryUsage"))
        vals = (_vp * 2)(cfnum(0xFF00), cfnum(5))  # Apple vendor page, temperature sensors
        kcb = _vp.in_dll(cf, "kCFTypeDictionaryKeyCallBacks")
        vcb = _vp.in_dll(cf, "kCFTypeDictionaryValueCallBacks")
        match = cf.CFDictionaryCreate(None, keys, vals, 2, ctypes.addressof(kcb), ctypes.addressof(vcb))
        self.client = iok.IOHIDEventSystemClientCreate(None)
        iok.IOHIDEventSystemClientSetMatching(self.client, match)
        services = iok.IOHIDEventSystemClientCopyServices(self.client)
        prod = cfstr("Product")
        buf = ctypes.create_string_buffer(256)
        self.die_services = []
        for i in range(cf.CFArrayGetCount(services)):
            sv = cf.CFArrayGetValueAtIndex(services, i)
            name = iok.IOHIDServiceClientCopyProperty(sv, prod)
            if name and cf.CFStringGetCString(name, buf, 256, _UTF8) and "tdie" in buf.value.decode():
                self.die_services.append(sv)
        self._services = services  # keep the array (and its services) alive

    def read(self) -> float | None:
        """Hottest SoC die temperature in °C, or None."""
        temps = []
        for sv in self.die_services:
            ev = self.iok.IOHIDServiceClientCopyEvent(sv, _TEMPERATURE_EVENT, 0, 0)
            if ev:
                v = self.iok.IOHIDEventGetFloatValue(ev, _TEMPERATURE_EVENT << 16)
                self.cf.CFRelease(ev)
                if 0 < v < 150:
                    temps.append(v)
        return max(temps) if temps else None


if __name__ == "__main__":
    t = DieTemperature()
    print("sensors ok:", t.ok, "| die sensors:", len(t.die_services), "| hottest:", t.read())
