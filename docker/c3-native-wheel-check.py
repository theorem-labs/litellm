#!/usr/bin/env python3
import ctypes
import hashlib
from pathlib import Path
from typing import Final
import zipfile

WHEEL, = Path('/tmp/native-wheel').glob('*.whl')
DESTINATION: Final = Path('/tmp/c3-wheel-check')
DESTINATION.mkdir()
with zipfile.ZipFile(WHEEL) as archive:
    MEMBER, = (name for name in archive.namelist()
              if name.startswith('litellm/rust_bridge/_native') and name.endswith('.so'))
    EXTENSION: Final = Path(archive.extract(MEMBER, DESTINATION))
library: Final = ctypes.CDLL(str(EXTENSION))
library.infra_9379_measurement_control.restype = ctypes.c_uint64
if library.infra_9379_measurement_control() != 9379:
    raise SystemExit('the edited Maturin wheel did not execute the planted Rust change')
with EXTENSION.open('rb') as source:
    digest: Final = hashlib.file_digest(source, 'sha256').hexdigest()
Path('/tmp/c3-native.sha256').write_text(digest + '\n')
print(f'Edited wheel sentinel returned 9379; extension SHA-256 {digest}')
