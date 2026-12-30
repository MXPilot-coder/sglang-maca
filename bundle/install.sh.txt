#!/usr/bin/env bash
# Build the pinned SGLang-MetaX source in a side-by-side environment.
set -euo pipefail

adapter_dir=$(cd -- "$(dirname -- "$0")" && pwd)
runtime_dir=${1:?Usage: bash install.sh NEW_RUNTIME_DIR}
base_python=${MXPILOT_PYTHON:-/opt/conda/bin/python}
export MACA_HOME=/opt/maca MACA_PATH=/opt/maca MACA_AI_VERSION=3.3.0.15

test "$(tr -d '[:space:]' < "$MACA_PATH/Version.txt")" = Version:3.3.0.15
"$base_python" -c 'import sys, torch; assert sys.version_info[:2] == (3, 10) and torch.__version__ == "2.8.0+metax3.3.0.2"'
mkdir "$runtime_dir"
cd "$runtime_dir"
mkdir wheels

fetch_verified() {
    local url=$1 destination=$2 checksum=$3
    curl -fsSL --retry 2 --connect-timeout 15 --max-time 240 "$url" -o "$destination.part"
    printf '%s  %s\n' "$checksum" "$destination.part" | sha256sum -c -
    mv "$destination.part" "$destination"
}

commit=0900c2e1cb5cea1ef75a3e8ed31c016a51830e5a
vendor=https://repos.metax-tech.com/r/maca-pypi/packages
mcoplib=0.3.0+maca3.3.0.15.torch2.8
flashinfer=0.2.6+metax3.3.0.2torch2.8
mcoplib_wheel=mcoplib-$mcoplib-cp310-cp310-linux_x86_64.whl
flashinfer_wheel=flashinfer-$flashinfer-cp310-cp310-linux_x86_64.whl
fetch_verified "https://codeload.github.com/MetaX-MACA/sglang/tar.gz/$commit" source.tar.gz \
    253bb5550b93fca4da4333b4a8f47260dd6be3e02fec59f6b53fc0a56473eac0
fetch_verified "$vendor/mcoplib/$mcoplib/$mcoplib_wheel" "wheels/$mcoplib_wheel" \
    0ac845e3bcac9bab32b9e4454938f36b8baed90b92fc2dd4ec7d4f92f90b534b
fetch_verified "$vendor/flashinfer/$flashinfer/$flashinfer_wheel" "wheels/$flashinfer_wheel" \
    cae5cd346c5b87dbe7adc4aa83adc2c9ac4968cedcc66ae81867e8119543ead2

tar -xzf source.tar.gz
src=sglang-$commit
git -C "$src" apply --check "$adapter_dir/migration.patch"
git -C "$src" apply "$adapter_dir/migration.patch"

"$base_python" -m venv --system-site-packages venv
export PATH="$PWD/venv/bin:$PATH"
python="$PWD/venv/bin/python"
printf '%s\n' 'torch==2.8.0+metax3.3.0.2' 'numpy<2' > constraints.txt
pip_install() {
    "$python" -m pip --isolated install --disable-pip-version-check -c constraints.txt "$@"
}
pip_install 'setuptools>=77,<81' 'setuptools-scm>=8,<10' wheel 'cmake>=3.26,<4' scikit-build-core build
pip_install --ignore-installed --no-deps ninja
"$python" -m pip --isolated wheel --disable-pip-version-check --no-deps --no-build-isolation -w wheels \
    "./$src/sgl-kernel" "./$src/python"
pip_install wheels/*.whl
# Load mcPyTorch before the vendor extension resolves libtorch.so.
"$python" -c 'import torch; import mcoplib.sgl_kernel, sgl_kernel, sglang; assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name())'
"$python" -m pip --isolated list --local --format=json > packages.json
