"""Own temporary app media and remove it on unload or after one hour."""
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import gettempdir, mkdtemp
from threading import Lock, Thread
from time import sleep, time

import getpass

_USER_ID = str(os.getuid()) if hasattr(os, 'getuid') else getpass.getuser()
ROOT = Path(gettempdir()) / f'wildlife-analyzer-{_USER_ID}'
UPLOADS = ROOT / 'uploads'
SESSIONS = ROOT / 'sessions'
os.environ['GRADIO_TEMP_DIR'] = str(UPLOADS)
AGE = 3600
REGISTRY = {}
LOCK = Lock()


def initialize():
    for directory in (ROOT, UPLOADS, SESSIONS):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    Thread(target=expire, daemon=True, name='wildlife-session-cleanup').start()


def expire():
    while True:
        cutoff = time() - AGE
        for root in (SESSIONS, UPLOADS):
            for folder in root.iterdir():
                try:
                    if folder.is_symlink() or folder.stat().st_mtime >= cutoff:
                        continue
                    if folder.is_dir():
                        shutil.rmtree(folder, ignore_errors=True)
                    else:
                        folder.unlink(missing_ok=True)
                except FileNotFoundError:
                    pass
        sleep(15)


def workspace(request, input_paths=()):
    key = request.session_hash or 'standalone'
    name = hashlib.sha256(key.encode()).hexdigest()[:24]
    base = SESSIONS / name
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.utime(base)
    folder = Path(mkdtemp(dir=base))
    with LOCK:
        paths = REGISTRY.setdefault(key, (base, set()))[1]
        for raw in input_paths:
            candidate = Path(raw).resolve()
            if candidate.is_relative_to(UPLOADS.resolve()):
                paths.add(candidate)
    return folder


def register(request, files):
    if not files:
        return
    key = request.session_hash or 'standalone'
    base = SESSIONS / hashlib.sha256(key.encode()).hexdigest()[:24]
    with LOCK:
        paths = REGISTRY.setdefault(key, (base, set()))[1]
        paths.update(p for f in files if (p := Path(f).resolve()).is_relative_to(UPLOADS.resolve()))


def clear(request):
    key = request.session_hash or 'standalone'
    with LOCK:
        previous = REGISTRY.pop(key, None)
        if previous:
            base, files = previous
            shutil.rmtree(base, ignore_errors=True)
            retained = set().union(*(paths for _, paths in REGISTRY.values()))
            for path in files - retained:
                path.unlink(missing_ok=True)
