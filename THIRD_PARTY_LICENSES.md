# Third-party licenses

The StereoREACH code in this repository is released under the [Apache License 2.0](LICENSE). Running the pipeline also uses the third-party code, checkpoints and models below, each under its own license, which you must also comply with. Several of them allow non-commercial research use only, so running the full pipeline is limited to non-commercial research unless you hold commercial licenses for those components.

## Components the pipeline runs

The first four are git submodules under `modules/`; their license files are also in your clone.

| Component | Used by | License |
| --- | --- | --- |
| [Fast-FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo) code and research checkpoint | step 01 | [NVIDIA Source Code License, non-commercial](https://github.com/NVlabs/Fast-FoundationStereo/blob/476f4249561f7c79ca707326954f9255643412a6/LICENSE.txt) |
| [DROID-W](https://github.com/MoyangLi00/DROID-W) | step 02 | [Apache 2.0](https://github.com/MoyangLi00/DROID-W/blob/c3414af6047d06bafc1a6645d09f23247f3b2cdc/LICENSE) |
| [WiLoR](https://github.com/rolpotamias/WiLoR) code and checkpoints | steps 03, 04 | [CC BY-NC-ND 4.0](https://github.com/rolpotamias/WiLoR/blob/fcb911312a38fa8badd30d9656a167485d61b8f9/license.txt) |
| [manotorch](https://github.com/lixiny/manotorch) | steps 06–08 | [Apache 2.0](https://github.com/lixiny/manotorch/blob/a2a70c591f91551078b7bb2af9b5d9f275b626e0/LICENSE) |
| [Ultralytics](https://github.com/ultralytics/ultralytics) (runs WiLoR's hand detector) | step 03 | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) |
| [MANO](https://mano.is.tue.mpg.de/) hand model | steps 04, 06–08 | [MANO license, non-commercial](https://mano.is.tue.mpg.de/license.html) |
| [smplx](https://github.com/vchoutas/smplx) (a WiLoR dependency) | step 04 | [SMPL-X license, non-commercial](https://github.com/vchoutas/smplx/blob/main/LICENSE) |
| [nvdiffrast](https://github.com/NVlabs/nvdiffrast) | step 08 | [NVIDIA Source Code License, non-commercial](https://github.com/NVlabs/nvdiffrast/blob/main/LICENSE.txt) |

## Code adapted into this repository

A few functions in `egoreach/` are adapted from other projects:

| Source | License | Adapted in |
| --- | --- | --- |
| [HaMeR](https://github.com/geopavlakos/hamer) | MIT | `egoreach/wilor_pose.py` (image crop and patch transform), `egoreach/mano_world.py` (`aa_to_rotmat`) |
| [DROID-W](https://github.com/MoyangLi00/DROID-W) | Apache 2.0 | `egoreach/droidw.py` (`dense_ba`) |

[NOTICE](NOTICE) lists them with their copyright notices and the MIT license text.
