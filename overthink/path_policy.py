"""Portable filesystem component policy for local model paths.

Reject Windows alternate data streams and device aliases even on POSIX so a
manifest or client request is portable and cannot change meaning on Windows.
"""
from __future__ import annotations

_DEVICES = {'CON','PRN','AUX','NUL','CONIN$','CONOUT$','CLOCK$'} | {
    prefix+digit for prefix in ('COM','LPT') for digit in '123456789¹²³'
}


def portable_component(name: str) -> bool:
    if not isinstance(name,str) or not name or name in ('.','..'):
        return False
    if any(c in '<>:"/\\|?*' or ord(c)<32 or ord(c)==127 for c in name):
        return False
    if name.endswith((' ','.')):
        return False
    # Windows device aliases remain reserved with extensions, e.g. NUL.txt.
    # Strip spaces before the first dot conservatively as well.
    return name.split('.',1)[0].rstrip(' ').upper() not in _DEVICES
