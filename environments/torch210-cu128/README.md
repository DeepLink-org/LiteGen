# Python 3.11 / PyTorch 2.10 / CUDA 12.8

This alternate packaging profile installs the LiteGen source from this
checkout with the dependency versions in `pyproject.toml`: Python 3.11,
PyTorch 2.10/cu128, Triton 3.6, and Transformers 5.13. The distribution and
import names are both `litegen`. Use either this profile or the root package
in an environment, since both install the same Python modules.

Application dependencies, datasets, launchers, and environment selection
belong to the consuming project.

## Install from the checkout

Run from the repository root with Python 3.11 available:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  -e ./environments/torch210-cu128
```

`requirements.lock` records the direct dependency pins for this profile;
it is not a complete transitive dependency lock.

The optional CUDA extensions are excluded from the default installation.
Request `./environments/torch210-cu128[flash-attn]` or
`./environments/torch210-cu128[apex]` only in an environment with the
corresponding build dependencies and a matching CUDA toolkit.

## Verify

```bash
.venv/bin/python -c 'import torch, litegen; print(torch.__version__, torch.version.cuda, litegen.__file__)'
```

Launch training using the consuming project's entrypoint and the Python
interpreter where this package is installed.
