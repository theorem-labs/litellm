#!/usr/bin/env python3
import ctypes
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

profile, cell, wheel_dir, native = sys.argv[1:]
report = Path('/report')
log = (report / f'{cell}.log').read_text()
bridge_commands = [line for line in log.splitlines() if re.search(r'\bRunning\b.*--crate-name _native\b', line)]
assert bridge_commands, 'no actual rustc invocation for the Rust/Python bridge'
command = bridge_commands[-1]
units = 1 if profile == 'fat' else 16
assert re.search(r'(?:^| )-C opt-level=3(?: |`|$)', command), command
assert re.search(rf'(?:^| )-C codegen-units={units}(?: |`|$)', command), command
if profile == 'fat':
    assert re.search(r'(?:^| )-C lto(?:=fat)?(?: |`|$)', command), command
elif profile == 'thin':
    assert re.search(r'(?:^| )-C lto=thin(?: |`|$)', command), command
else:
    assert not re.search(r'(?:^| )-C lto(?:=(?:thin|fat|yes))?(?: |`|$)', command), command

fresh = re.findall(r'^\s+Fresh (\S+)', log, re.M)
compiled = re.findall(r'^\s+Compiling (\S+)', log, re.M)
assert 'litellm-python-bridge' in compiled, 'edited/native bridge did not compile'
assert 'litellm-python-bridge' not in fresh, 'ambiguous bridge cache classification'
if cell == 'edited-reused':
    assert fresh, 'the warm run did not reuse any Cargo unit'

wheels = list(Path(wheel_dir).glob('*.whl'))
assert len(wheels) == 1, wheels
wheel = report / f'{cell}-{wheels[0].name}'
shutil.copyfile(wheels[0], wheel)
with zipfile.ZipFile(wheel) as archive:
    names = [name for name in archive.namelist() if name.startswith('litellm/rust_bridge/_native') and name.endswith('.so')]
    assert len(names) == 1, names
    extension = report / f'{cell}-_native.abi3.so'
    extension.write_bytes(archive.read(names[0]))

library = ctypes.CDLL(str(extension))
symbol = getattr(library, 'infra_9379_measurement_control', None)
if cell == 'cold':
    assert symbol is None, 'unedited control unexpectedly exports the scratch function'
else:
    assert symbol is not None, 'edited bridge function missing from the packaged extension'
    symbol.restype = ctypes.c_uint64
    assert symbol() == 9379

def sha(path):
    with open(path, 'rb') as data:
        return hashlib.file_digest(data, 'sha256').hexdigest()

require_matching = None
if cell == 'edited-reused':
    require_matching = sha(report / 'edited-clean-_native.abi3.so') == sha(extension)
    assert sha(report / 'cold-_native.abi3.so') != sha(extension), 'the source edit did not change the packaged extension'
metric = re.findall(r'^wall_seconds=([0-9.]+) user_seconds=([0-9.]+) system_seconds=([0-9.]+)$', log, re.M)
assert len(metric) == 1, metric
result = {
    'profile': profile, 'cell': cell, 'wall_seconds': float(metric[0][0]),
    'user_seconds': float(metric[0][1]), 'system_seconds': float(metric[0][2]),
    'compiled_count': len(compiled), 'fresh_count': len(fresh),
    'compiled': sorted(set(compiled)), 'fresh': sorted(set(fresh)), 'rustc': command,
    'wheel_sha256': sha(wheel), 'wheel_bytes': wheel.stat().st_size,
    'extension_sha256': sha(extension), 'extension_bytes': extension.stat().st_size,
    'native_target_sha256': sha(native), 'clean_and_reused_binary_match': require_matching,
}
(report / f'{cell}.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, sort_keys=True))
if require_matching is False:
    raise SystemExit('edited-clean and edited-reused extension bytes differ')
