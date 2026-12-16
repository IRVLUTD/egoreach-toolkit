# Installing EgoREACH

EgoREACH runs three third-party models and one MANO library, each from its unmodified upstream repository under `modules/`:

| Module | Upstream | Used by |
|---|---|---|
| Fast-FoundationStereo | [NVlabs/Fast-FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo) | pose annotation step 01: stereo depth |
| DROID-W | [MoyangLi00/DROID-W](https://github.com/MoyangLi00/DROID-W) | pose annotation step 02: camera poses |
| WiLoR | [rolpotamias/WiLoR](https://github.com/rolpotamias/WiLoR) | pose annotation steps 03 and 04: hand detection, hand pose |
| manotorch | [lixiny/manotorch](https://github.com/lixiny/manotorch) | steps 06–08, left and right MANO hand models |

Their dependencies conflict, so each model gets its own [uv](https://docs.astral.sh/uv/) environment, built from `requirements/<module>/`. Each pipeline step runs in the environment of the module it uses, and steps pass their results to each other as files in the episode directory. Installing takes three steps:

1. [Check the requirements](#1-requirements)
2. [Clone the repository and build the environments](#2-clone-and-build-the-environments)
3. [Download the checkpoints and MANO models](#3-checkpoints-and-mano-models)

Then [run the demo episode](#4-check-the-installation) to check that everything works.

## 1. Requirements

| | Needed | Tested with |
|---|---|---|
| OS | Linux x86_64, glibc 2.31 or newer (Ubuntu 20.04 or newer); `open3d`'s wheels need it | Ubuntu 22.04, Ubuntu 24.04 |
| GPU | NVIDIA, compute capability 8.9 or lower for DROID-W (see below) | RTX 4090, RTX 6000 Ada |
| NVIDIA driver | one that supports CUDA 12.8 (R570 or newer) | 580 |
| CUDA toolkit | 12.4 or newer 12.x, with a host compiler it supports; only for compiling DROID-W's two extensions | 12.4 with gcc 11.4, 12.6 with gcc 13.3 |
| Tools | `git`, `uv` 0.11 or newer (install with `curl -LsSf https://astral.sh/uv/install.sh \| sh`) | uv 0.11, 0.13 |
| Disk | about 21 GB for the three environments, about 2.7 GB of checkpoints, plus uv's download cache | |
| Network | during setup, and on DROID-W's first run (it downloads its feature model) | |

uv downloads the Python it needs (3.12) by itself. At run time the environments use the CUDA libraries that ship with PyTorch: the CUDA toolkit is only needed for the build.

**GPU limit of DROID-W.** DROID-W's `setup.py`, which EgoREACH leaves unchanged, compiles its `droid_backends` extension for compute capabilities 6.0 to 8.6 only, without PTX. That code runs on Ampere and Ada GPUs (8.0 to 8.9: RTX 30 and 40 series, A100, A5000/A6000, RTX 6000 Ada, L40). It does not load on Hopper (H100) or Blackwell (RTX 50 series, B200), where step 02 fails with "no kernel image is available for execution on the device". Its `lietorch` extension is built as compute 7.5 PTX, which the driver compiles for your GPU on first use. That is why the driver must be at least as new as the CUDA toolkit you compile with.

## 2. Clone and build the environments

```bash
git clone https://github.com/IRVLUTD/egoreach-toolkit.git
cd egoreach-toolkit
scripts/setup_envs.sh
```

Clone without `--recursive`. The setup script fetches the module submodules itself (manotorch with WiLoR's environment, which runs it), and inside DROID-W only `thirdparty/lietorch`. DROID-W's other nested submodules serve its mapping and evaluation code. One of them (FiT3D) has an SSH URL, so a recursive clone fails without GitHub SSH keys.

The script builds these environments under `.venvs/`. The WiLoR environment also includes nvdiffrast for the optional rendering step 08.

| Environment | Python / PyTorch / CUDA | Size | Runs |
|---|---|---|---|
| `.venvs/fast-foundationstereo` | 3.12 / 2.11.0 / 12.8 | 8.4 GB | `pose_annotation/01_ffs_stereo_depth.py` |
| `.venvs/droid-w` | 3.12 / 2.5.1 / 12.4 | 5.7 GB | `pose_annotation/02_droidw_camera_pose.py` |
| `.venvs/wilor` | 3.12 / 2.11.0 / 12.8 | 7.4 GB | `pose_annotation/03_wilor_hand_detection.py` to `08_pose_teaser_rendering.py` |

For DROID-W the script compiles two CUDA extensions from source: lietorch takes 10 to 15 minutes and `droid_backends` about 5. After each environment it imports the module's model code and prints a line such as `imports OK: python 3.12.14, torch 2.5.1+cu124, CUDA available: True`. At the end it lists the checkpoint files from step 3 as `found` or `MISSING`.

Options:

```bash
scripts/setup_envs.sh droid-w                                  # only some environments: fast-foundationstereo, wilor, droid-w
scripts/setup_envs.sh --fresh droid-w                          # delete the environment (and DROID-W's build folders) first
CUDA_HOME=/usr/local/cuda-12.4 scripts/setup_envs.sh droid-w   # the CUDA toolkit to compile with (default: nvcc on PATH, else /usr/local/cuda)
MAX_JOBS=16 scripts/setup_envs.sh droid-w                      # parallel compile jobs (default: CPU count, at most 8)
VENV_ROOT=/fast/disk/egoreach-venvs scripts/setup_envs.sh      # put the environments elsewhere
```

Running the script again is safe. It updates existing environments in place and compiles DROID-W's extensions only if they are not installed yet.

### What the script runs

The same steps by hand, from the repository root, if you would rather run them yourself:

```bash
git submodule update --init modules/Fast-FoundationStereo modules/WiLoR modules/DROID-W modules/manotorch
git -C modules/DROID-W submodule update --init --recursive thirdparty/lietorch

# Fast-FoundationStereo
uv venv .venvs/fast-foundationstereo --python 3.12
uv pip install --python .venvs/fast-foundationstereo/bin/python -r requirements/fast-foundationstereo/torch.txt
uv pip install --python .venvs/fast-foundationstereo/bin/python -r requirements/fast-foundationstereo/requirements.txt

# WiLoR environment for steps 03–08, including manotorch, chumpy and the nvdiffrast wheel
uv venv .venvs/wilor --python 3.12
uv pip install --python .venvs/wilor/bin/python -r requirements/wilor/torch.txt
uv pip install --python .venvs/wilor/bin/python -r requirements/wilor/requirements.txt --excludes requirements/wilor/excludes.txt
uv pip install --python .venvs/wilor/bin/python pip setuptools wheel
uv pip install --python .venvs/wilor/bin/python --no-build-isolation \
    "chumpy @ git+https://github.com/mattloper/chumpy@580566eafc9ac68b2614b64d6f7aaa84eebb70da"
uv pip install --python .venvs/wilor/bin/python --no-deps --no-index \
    --find-links https://miropsota.github.io/torch_packages_builder/nvdiffrast/ "nvdiffrast==0.4.0+253ac4fpt2.11.0cu128"

# DROID-W; the extensions compile against the torch already in the environment, so without isolation
uv venv .venvs/droid-w --python 3.12
uv pip install --python .venvs/droid-w/bin/python -r requirements/droid-w/torch.txt
uv pip install --python .venvs/droid-w/bin/python -r requirements/droid-w/requirements.txt
export CUDA_HOME=/usr/local/cuda-12.4 PATH=/usr/local/cuda-12.4/bin:$PATH MAX_JOBS=8
uv pip install --python .venvs/droid-w/bin/python --no-build-isolation modules/DROID-W/thirdparty/lietorch
uv pip install --python .venvs/droid-w/bin/python --no-build-isolation modules/DROID-W
```

Install each `torch.txt` on its own, before `requirements.txt`. `torch.txt` replaces the package index with PyTorch's. In a combined command, every other package would be looked up there too.

### How the environments differ from the upstream READMEs

The upstream READMEs use conda and older or unpinned versions. The environments here are what we tested; the header of each `requirements/*/requirements.txt` lists every package left out and why.

- **DROID-W uses PyTorch 2.5.1 with CUDA 12.4, not 2.1.0 with CUDA 11.8.** Its CUDA sources and the lietorch commit it pins pass `tensor.type()` to PyTorch's dispatch macros. PyTorch 2.6 removed that form, so 2.5.1 is the newest release that builds them unchanged. A CUDA 12 toolkit also works with current compilers, which CUDA 11.8 does not.
- **DROID-W without its depth and mapping packages.** EgoREACH gives DROID-W stereo depth, so `mmcv-full` and `mmengine` (for its Metric3D depth model) are not installed. Also left out: the Gaussian-splatting rasteriser and `simple-knn`, `evo`, `OpenEXR`, `xformers` and the GUI packages.
- **Fast-FoundationStereo and WiLoR use PyTorch 2.11 with CUDA 12.8**, with only the packages their inference code imports.
- **WiLoR's hand detector runs with Ultralytics 8.4.104, not the 8.1.34 WiLoR pins**, which predates PyTorch 2.6's checkpoint-loading defaults. Ultralytics' `opencv-python` requirement is excluded (`requirements/wilor/excludes.txt`): `opencv-python-headless` provides the same `cv2` without the GUI and its `libGL` dependency. EgoREACH sets `YOLO_OFFLINE` and `YOLO_AUTOINSTALL=0` before loading Ultralytics, so detection makes no network requests, sends no usage analytics and installs nothing at run time.
- **`timm==0.9.10` with `huggingface_hub` 1.x.** timm 0.9.10 cannot use `huggingface_hub` 2.x: it then reports the package as missing.
- **manotorch is not installed as a package.** EgoREACH puts `modules/manotorch` on the Python path, which also gives manotorch's own MANO loader (`mano/webuser`, which needs chumpy). Its only extra dependency is `deprecation`.

## 3. Checkpoints and MANO models

Download the files below, accept the model terms, and place the files at these paths.

| File | Size | Put it in | Get it from |
|---|---|---|---|
| `model_best_bp2_serialize.pth`, `cfg.yaml` (the `23-36-37` checkpoint) | 71 MB | `modules/Fast-FoundationStereo/weights/23-36-37/` | the research checkpoints in [Fast-FoundationStereo's README](https://github.com/NVlabs/Fast-FoundationStereo#weights-and-trade-off) (Google Drive folder `23-36-37`) |
| `droid.pth` | 16 MB | `modules/DROID-W/pretrained/` | [DROID-W's README](https://github.com/MoyangLi00/DROID-W), installation step 8 |
| `wilor_final.ckpt`, `detector.pt` | 2.6 GB | `modules/WiLoR/pretrained_models/` | [WiLoR's README](https://github.com/rolpotamias/WiLoR); the commands are below |
| `MANO_RIGHT.pkl` | 4 MB | `modules/WiLoR/mano_data/` and `modules/manotorch/assets/mano/models/` | the [MANO website](https://mano.is.tue.mpg.de), `models/` in the MANO archive |
| `MANO_LEFT.pkl` | 4 MB | `modules/manotorch/assets/mano/models/` | same MANO archive |

```bash
wget https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt -P modules/WiLoR/pretrained_models/
wget https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/wilor_final.ckpt -P modules/WiLoR/pretrained_models/
```

Run `scripts/setup_envs.sh` again to see which files are still missing.

DROID-W also loads the FiT3D feature model through `torch.hub` on its first run. It fetches code from `github.com/ywyue/FiT3D` and 84 MB of weights from Hugging Face into `~/.cache/torch/hub`. On a machine without internet access, run step 02 once on a connected machine and copy `~/.cache/torch/hub` over.

## 4. Check the installation

Run the demo episode as described in [Usage](README.md#usage). The installation works when step 07 writes `data/demo_episode/hand_pose.npz`.

## Troubleshooting

- **`no nvcc in ...` or `needs a CUDA 12.x toolkit`.** Point `CUDA_HOME` at a CUDA 12.x toolkit (the folder containing `bin/nvcc`). Only the DROID-W environment needs it.
- **The DROID-W compile fails with `unsupported GNU version`.** The toolkit does not support your default gcc. Install a version it supports and pass it to nvcc, for example `NVCC_PREPEND_FLAGS='-ccbin /usr/bin/g++-12' scripts/setup_envs.sh --fresh droid-w`.
- **`no kernel image is available for execution on the device` in step 02.** The GPU is newer than compute capability 8.9; see the [GPU limit](#1-requirements).
- **Step 02 stalls during tracking.** Try prefixing the command with `OMP_NUM_THREADS=1` to limit CPU threading.
- **`xFormers not available` and a Hugging Face `unauthenticated requests` warning** are harmless.
- **One checkout used from several machines (for example over NFS).** A uv environment links to the Python that uv installed in the home directory of the user who built it. Build one set of environments per machine: `VENV_ROOT=.venvs/hosts/$(hostname) scripts/setup_envs.sh`, and use the corresponding environment's `bin/python` in each command above. If git reports `detected dubious ownership` because the checkout belongs to another user, mark the checkout and its submodules as safe (`git config --global --add safe.directory <path>` for each), since the setup script also runs git inside the submodules.
