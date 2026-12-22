#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
from typing import Final

ROOT: Final = Path('/app/litellm-rust')
SEED: Final = Path('/c3-seed')
KEY: Final = 'inputs.json'
CARGO_HOME: Final = Path('/root/.cargo')
CACHE_TAG: Final = 'CACHEDIR.TAG'
CACHE_SIGNATURE: Final = b'Signature: 8a477f597d28d172789f06886806bc55'


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tagged_cache(target: Path) -> bool:
    tag = target / CACHE_TAG
    if tag.is_symlink() or not tag.is_file():
        return False
    with tag.open('rb') as source:
        return source.read(len(CACHE_SIGNATURE)) == CACHE_SIGNATURE


def mark_writer_cache() -> None:
    target = ROOT / 'target'
    if target.is_symlink() or not (target / 'release/lib_native.so').is_file():
        raise SystemExit('cannot mark a cache without the writer-generated release target')
    if not tagged_cache(target):
        with (target / CACHE_TAG).open('xb') as tag:
            tag.write(CACHE_SIGNATURE + b'\n# Native build cache created by the scratch writer.\n')


def source_files(root: Path):
    for directory, dirs, files in os.walk(root):
        parent = Path(directory)
        if parent == root and 'target' in dirs:
            dirs.remove('target')
        yield from (parent / name for name in dirs if (parent / name).is_symlink())
        yield from (parent / name for name in files)


def sources(root: Path) -> dict[str, tuple[int, str, str]]:
    return {
        str(path.relative_to(root)): (stat.S_IMODE(path.lstat().st_mode),
                                      'link' if path.is_symlink() else 'file',
                                      str(path.readlink()) if path.is_symlink() else digest(path))
        for path in source_files(root)
    }


def inputs() -> dict[str, str | dict[str, str]]:
    flags = ('native-uv.toml', 'pyproject.toml', '.cargo/config.toml',
             'rust-toolchain.toml', 'litellm-rust/Cargo.lock')
    manifests = sorted(ROOT.glob('crates/**/Cargo.toml'))
    return {
        'rustc': subprocess.check_output(['rustc', '-vV'], text=True),
        'cargo': subprocess.check_output(['cargo', '-V'], text=True),
        'python': str(sys.version_info),
        'abi': str(sysconfig.get_config_var('SOABI')),
        'helper': digest(Path(__file__)),
        'environment': {name: os.environ[name] for name in (
            'CARGO_BUILD_TARGET', 'CARGO_ENCODED_RUSTFLAGS', 'CARGO_HOME', 'CARGO_PROFILE_RELEASE_CODEGEN_UNITS',
            'CARGO_PROFILE_RELEASE_LTO', 'CARGO_PROFILE_RELEASE_OPT_LEVEL', 'CARGO_TARGET_DIR',
            'CC', 'CFLAGS', 'CXX', 'CXXFLAGS', 'LDFLAGS', 'MATURIN_PEP517_ARGS', 'PATH', 'PYO3_CONFIG_FILE',
            'PYO3_BUILD_EXTENSION_MODULE', 'PYO3_PYTHON', 'PYTHON_SYS_EXECUTABLE', 'RUSTC', 'RUSTC_WRAPPER',
            'RUSTFLAGS', 'SOURCE_DATE_EPOCH', 'UV_PYTHON_DOWNLOADS', 'XDG_CACHE_HOME',
        ) if name in os.environ},
        'inputs': {str(path.relative_to(ROOT.parent)): digest(path)
                   for path in (*(ROOT.parent / flag for flag in flags), ROOT / 'Cargo.toml', *manifests)},
    }


def package_roots() -> tuple[tuple[Path, str], ...]:
    metadata = json.loads(subprocess.check_output(
        ['cargo', 'metadata', '--no-deps', '--locked', '--offline', '--format-version', '1'], cwd=ROOT,
    ))
    members = set(metadata['workspace_members'])
    return tuple(sorted(((Path(p['manifest_path']).parent.relative_to(ROOT), p['name'])
                         for p in metadata['packages'] if p['id'] in members),
                        key=lambda item: len(item[0].parts), reverse=True))


def remove_owned_target() -> None:
    target = ROOT / 'target'
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.exists():
        shutil.rmtree(target)


def install_seed(allowed_paths: frozenset[str]) -> None:
    if not (SEED / KEY).is_file():
        print('native seed: absent; empty Cargo target')
        return
    if json.loads((SEED / KEY).read_text()) != inputs():
        print('native seed: compiler, ABI or Cargo inputs differ; empty Cargo target')
        return
    snapshot = SEED / 'litellm-rust'
    before, after = sources(snapshot), sources(ROOT)
    if any(kind == 'link' for _, kind, _ in (*before.values(), *after.values())):
        print('native seed: workspace source contains a symlink; empty Cargo target')
        return
    changed = sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))
    if not set(changed) <= allowed_paths:
        print(f"native seed: changed paths outside this probe's reviewed inputs; empty Cargo target: {changed}")
        return
    roots = package_roots()
    owners = tuple(tuple(name for parent, name in roots if Path(path).is_relative_to(parent))
                   for path in changed)
    if any(len(matches) != 1 for matches in owners):
        print(f'native seed: changed paths without one package owner; empty Cargo target: {changed}')
        return
    target = snapshot / 'target'
    if not tagged_cache(target):
        print('native seed: writer CACHEDIR.TAG is missing or invalid; empty Cargo target')
        return
    registry = CARGO_HOME / 'registry'
    if not (target / 'release/lib_native.so').is_file() or not (SEED / 'cargo-registry').is_dir():
        print('native seed: missing checked release target or registry sources; empty Cargo target')
        return
    if registry.exists() or registry.is_symlink():
        print('native seed: cannot replace an existing Cargo registry; empty Cargo target')
        return
    packages = sorted({name for matches in owners for name in matches})
    CARGO_HOME.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.c3-target-', dir=ROOT) as target_temp, \
         tempfile.TemporaryDirectory(prefix='.c3-cargo-', dir=CARGO_HOME) as cargo_temp:
        staged_target = Path(target_temp) / 'target'
        staged_registry = Path(cargo_temp) / 'registry'
        shutil.copytree(SEED / 'cargo-registry', staged_registry, symlinks=True)
        shutil.copytree(target, staged_target, symlinks=True)
        for name in packages:
            subprocess.run(['cargo', 'clean', '--release', '--locked', '--offline', '--target-dir',
                            str(staged_target), '--package', name], cwd=ROOT, check=True,
                           env={**os.environ, 'CARGO_HOME': cargo_temp, 'CARGO_BUILD_BUILD_DIR': str(staged_target)})
        for path in changed:
            live = ROOT / path
            if live.exists():
                live.touch()
        staged_registry.rename(registry)
        try:
            staged_target.rename(ROOT / 'target')
        except OSError:
            shutil.rmtree(registry)
            raise
    print(f'native seed: changed_paths={json.dumps(changed)} invalidated_packages={json.dumps(packages)}')


def restore(allowed_paths: frozenset[str]) -> None:
    remove_owned_target()
    try:
        install_seed(allowed_paths)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        remove_owned_target()
        print(f'native seed: rejected {type(error).__name__}; empty Cargo target')


if __name__ == '__main__':
    match sys.argv[1:]:
        case ['inputs']:
            mark_writer_cache()
            print(json.dumps(inputs(), sort_keys=True))
        case ['restore']:
            restore(frozenset({
                'crates/python-bridge/src/lib.rs',
                'crates/token-counter/src/tiktoken.rs',
            }))
        case _:
            raise SystemExit('expected inputs or restore')
