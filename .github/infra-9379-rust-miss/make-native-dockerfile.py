#!/usr/bin/env python3
"""Use the release's native stage up to, but not including, its timed compile."""
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_text()
marker = '# The 3000 s bound is less than three times'
assert source.count(marker) == 1, 'native build boundary changed'
assert 'FROM builder-base AS rust-native\n' in source.split(marker, 1)[0]
assert 'maturin pep517 build-wheel -i /usr/bin/python3.13 --out /tmp/native-wheel' in source
print(source.split(marker, 1)[0].rstrip())
print(r'''
# The requested toolchain is an explicit override of the release's Wolfi Rust package.
RUN curl --fail --silent --show-error --location --retry 4 --output /tmp/rust-pin.tar.xz \
        https://static.rust-lang.org/dist/rust-1.98.0-x86_64-unknown-linux-gnu.tar.xz && \
    printf '%s  %s\n' ed8ee2df70909c88cbaf87a6cfa3920dac00b537de12a6abe6906641e0f5952f /tmp/rust-pin.tar.xz | sha256sum --check - && \
    mkdir /tmp/rust-pin && \
    bash -o pipefail -c 'xz --decompress --stdout /tmp/rust-pin.tar.xz | tar -C /tmp/rust-pin --strip-components=1 -xf -' && \
    /tmp/rust-pin/install.sh --prefix=/opt/rust-pin --components=rustc,cargo,rust-std-x86_64-unknown-linux-gnu && \
    rm -rf /tmp/rust-pin /tmp/rust-pin.tar.xz
ENV PATH="/opt/rust-pin/bin:${PATH}"
RUN mkdir -p /app/litellm/rust_bridge /tmp/native-wheel && \
    touch /app/litellm/__init__.py /app/litellm/rust_bridge/__init__.py
'''.lstrip())
