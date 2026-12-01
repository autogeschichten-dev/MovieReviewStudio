"""User-bound Windows storage for provider credentials."""
import base64
import os

from .ai_settings import settings

_session = {}


def dpapi(payload, *, protect):
    import ctypes as c
    from ctypes import wintypes

    class Blob(c.Structure):
        _fields_ = [("length", wintypes.DWORD), ("data", c.POINTER(c.c_ubyte))]

    source = (c.c_ubyte * len(payload)).from_buffer_copy(payload)
    incoming, outgoing = Blob(len(payload), source), Blob()
    library = c.WinDLL("crypt32", use_last_error=True)
    transform = library.CryptProtectData if protect else library.CryptUnprotectData
    transform.argtypes = (c.POINTER(Blob), c.c_void_p, c.c_void_p, c.c_void_p,
                          c.c_void_p, wintypes.DWORD, c.POINTER(Blob))
    transform.restype = wintypes.BOOL
    if not transform(c.byref(incoming), None, None, None, None, 1, c.byref(outgoing)):
        raise OSError("Windows could not access the protected credential.")
    free = c.WinDLL("kernel32").LocalFree
    free.argtypes, free.restype = (c.c_void_p,), c.c_void_p
    try:
        return c.string_at(outgoing.data, outgoing.length)
    finally:
        free(outgoing.data)


def save(name, value):
    key = f"production/{name}"
    stored = settings()
    value = value.strip()
    if os.name == "nt":
        encrypted = base64.b64encode(dpapi(value.encode(), protect=True)).decode() if value else ""
        stored.setValue(f"{key}_protected", encrypted)
        stored.remove(key)
        stored.sync()
    else:
        _session[name] = value


def load(name):
    key = f"production/{name}"
    stored = settings()
    if os.name != "nt":
        return _session.get(name, stored.value(key, "", str))
    payload = stored.value(f"{key}_protected", "", str)
    if payload:
        return dpapi(base64.b64decode(payload), protect=False).decode()
    legacy = stored.value(key, "", str)
    if legacy:
        save(name, legacy)
    return legacy


def tmdb():
    token = load("tmdb_token")
    return ("", token) if token else (load("tmdb_key"), "")
