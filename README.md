<div align="center">

# 🍝 Spaghetti Splatting

***Differentiating Curvilinear Dirac Masses via Convolution***<br>
**Official code · Gaussian kernel**

[George Shramko](https://shramko.ca/)<sup>1</sup>,
[Shrisudhan Govindarajan](https://shrisudhan.github.io)<sup>1,2</sup>,
[Rudy Lam](https://rudylam.github.io/)<sup>1</sup>,
[Yizheng Xie](https://xieyizheng.com)<sup>1</sup>,
[Daniel Rebain](https://scholar.google.com/citations?user=h-qFKrQAAAAJ)<sup>2,3</sup>,
[David B. Lindell](https://davidlindell.com)<sup>4</sup>,
[Andrea Tagliasacchi](https://theialab.ca)<sup>1,2,4</sup>

<sub><sup>1</sup>Simon Fraser University &nbsp; <sup>2</sup>Wayve Labs &nbsp; <sup>3</sup>University of British Columbia &nbsp; <sup>4</sup>University of Toronto</sub>

[![arXiv](https://img.shields.io/badge/arXiv-2611.12716-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.12716)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg?logo=githubpages&logoColor=white)](https://spaghetti-splatting.github.io/)
[![Viewer](https://img.shields.io/badge/Interactive-Viewer-1F6F4A.svg?logo=webgpu&logoColor=white)](https://spaghetti-splatting.github.io/scenes/?scene=room_full)
[![Beta kernel](https://img.shields.io/badge/Code-Beta%20kernel-6E40C9.svg?logo=github&logoColor=white)](https://github.com/theialab/spaghetti-splatting-beta)
<br>
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-yellow.svg)](LICENSE.md)
![Python](https://img.shields.io/badge/Python-3.11-3776ab.svg?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4.0-ee4c2c.svg?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.6-76b900.svg?logo=nvidia&logoColor=white)

<img src="assets/teaser.jpg" width="100%" alt="A plate of spaghetti reconstructed with Spaghetti Splatting. The insets show the rendered image and the curves."/>

</div>

This repository holds the official code of **Spaghetti Splatting** with the **Gaussian kernel**.
Spaghetti Splatting represents a scene with polylines of line segments.
It convolves each segment with a Gaussian kernel, and it volume renders each segment so that connected segments composite without overcounting at their joints.
A point is a segment of zero length, so the representation contains 3D Gaussian Splatting.

The code of the Beta kernel is in a separate repository: [Spaghetti Splatting (Beta kernel)](https://github.com/theialab/spaghetti-splatting-beta).

## 🔧 Installation

The code needs an NVIDIA GPU and conda. It is tested on Linux. `environment.yml` lists the Python packages and the CUDA compiler
that the code needs, at the versions of the environment that trained the paper runs.

Clone the repository:

```bash
git clone https://github.com/theialab/spaghetti-splatting.git --recursive
cd spaghetti-splatting
```

The rasterizer is in its own repository, [Spaghetti Splatting Rasterizer](https://github.com/theialab/spaghetti-rasterizer).
The Gaussian and the Beta repository use it as the git submodule `submodules/spaghetti-rasterizer`.

Create and activate the environment:

```bash
conda env create -f environment.yml
conda activate spaghetti-gaussian
```

Build and install the rasterizer and `simple-knn` into the environment, with the CUDA compiler of the environment:

```bash
pip install --no-build-isolation ./submodules/spaghetti-rasterizer ./submodules/simple-knn
```

## 📦 Data

The loaders read these scene folders:

- [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) (`scene_type` `indoors` or `outdoors`): the public scene folder with `sparse/0` and `images_2` (indoor
  scenes) or `images_4` (outdoor scenes). Every 8th view is a test view.
- [Shelly](https://research.nvidia.com/labs/toronto-ai/adaptive-shells/) (`scene_type` `blender`): a scene folder in the Blender format, with `transforms_train.json`,
  `transforms_test.json`, `train/` and `test/`, and the images over white. The paper uses the test-excluded split of
  `tools/shelly_split.py`.
- Fuzzy (`scene_type` `fuzzy`): our prepared scene folders ([Hugging Face](https://huggingface.co/datasets/shaygeko/spaghetti-splatting-fuzzy)), made from the original
  [Fuzzy dataset](https://huggingface.co/datasets/kenji-tojo/fuzzy_dataset) (MIT license). Each scene folder holds `sparse/0`,
  the RGB target images `images_4_masked` and the calibration exclude masks `calibration_exclude_masks`.
  We provide new object masks, since we have found that in the original dataset calibration cubes were excluded in some
  views but not in others. We thank the authors for the valuable work put in to create these captures. Every 8th view is a
  test view.

Each config names its scene folder as `data/<dataset>/<scene>`, relative to the repository root:
`data/mipnerf360/<scene>`, `data/shelly/<scene>` and `data/fuzzy/<scene>`. Put the scene folders there, or link
`data` or a dataset folder to an existing copy with `ln -s`. Run the commands from the repository root.

## 🚀 Training

`configs/<dataset>/<scene>.yml` holds the arguments of each scene, with its scene folder. Each config has polyline merging on
(`polyline_merge` is `true` by default).
Give the output folder on the command line:

```bash
python train.py --config configs/mipnerf360/bicycle.yml --dst <output folder>
python train.py --config configs/shelly/kitten.yml --dst <output folder>
python train.py --config configs/fuzzy/cactus1.yml --dst <output folder>
```

## 📊 Evaluation

After the training, the trainer evaluates the test views. It writes `checkpoints/latest.pt`, `eval.json` and the 8-bit
test renders `test_renders/<view>.png` to the output folder. `eval.json` holds PSNR, SSIM, LPIPS (VGG) and the FPS of
the colour renders of the test views. With `polyline_merge true`, it also holds the block `polylines`, with
`mean_component_size`, the mean size of the connected components.

For a Fuzzy scene, the trainer also writes `fuzzy_eval.json`, with the Fuzzy numbers of the paper. These numbers are
PSNR, SSIM and LPIPS of the 8-bit test renders, on the pixels outside the calibration exclude mask. PSNR uses one MSE over the
three channels.

To evaluate a trained run again:

```bash
python test.py --config <output folder>/config.yml
```

`test.py` loads `checkpoints/latest.pt` from the folder of `config.yml`.
It writes `eval.json`, `test_renders/` and, for a Fuzzy scene, `fuzzy_eval.json` to this folder.
An argument on the command line overrides the value in `config.yml`, for example `--src` when the scene folder moved.

To measure the FPS of a trained run:

```bash
python benchmark.py --config <output folder>/config.yml
```

`benchmark.py` renders the test views with `checkpoints/latest.pt` and prints the FPS and the GPU.

## 🛠️ Tools

- `tools/model_size.py <output folder>`: the model size of a trained run, the bytes of the model tensors that do not
  hold one value for every segment.
- `tools/shelly_split.py <source scene folder> <new scene folder>`: the test-excluded split of a Shelly scene. Each
  train view whose pose is within 1e-3 of a test pose leaves the train set. This prepares the input; it is not a
  part of the method.

## 🧪 Ablation

The full model of the ablation uses the config of the scene, `configs/<dataset>/<scene>.yml`, without an extra argument.
Each other arm uses this config plus one argument:

| Arm | Argument |
|---|---|
| no midpoint split | `--mcmc_midpoint_split off` |
| no growth copy | `--mcmc_growth_copy off` |
| no polyline merging | `--polyline_merge false` |
| no endpoint attraction | `--polyline_attraction off` |

For example, this command trains the arm without polyline merging on the Mip-NeRF 360 scene bicycle:

```bash
python train.py --config configs/mipnerf360/bicycle.yml --dst <output folder> --polyline_merge false
```

## 💇 Hair

**Data.** Hairstyles and head prior from [GeomHair](https://github.com/rachmadionl/GeomHair) (models 107, 108, 147,
261, 310, 319, 380, 381), scalp masks from [FLAME](https://flame.is.tue.mpg.de/), and `wCurly` with the `woman` head
from [Cem Yuksel's hair models](https://www.cemyuksel.com/research/hairmodels/). We made the scenes with
`tools/hair/convert_yuksel.py`, `tools/hair/make_scene.py` and Blender 4.0.2 (`tools/hair/render_blender.py`).

**Train.**
```bash
python train_hair.py --config configs/hair/geomhair_380.yml --dst output/geomhair_380
```

**Evaluate** (strand F1 at 2, 3 and 4 mm):
```bash
python tools/hair/eval_strands.py --run output/geomhair_380
```

## 🙏 Acknowledgements

The rasterizer started from the code of [Triangle Splatting](https://github.com/trianglesplatting/triangle-splatting).
The rasterizer, the scene loaders, and `simple-knn` come from [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting).
The relocation and the position noise follow [3DGS-MCMC](https://github.com/ubc-vision/3dgs-mcmc).
The colour model follows [Spherical Voronoi](https://github.com/sphericalvoronoi/sphericalvoronoi).
The rasterizer uses [GLM](https://github.com/g-truc/glm).
We thank the authors of these projects for their code.

## 📖 Citation

```bibtex
@article{shramko2026spaghetti,
  title={Spaghetti Splatting: Differentiating Curvilinear Dirac Masses via Convolution},
  author={Shramko, George and Govindarajan, Shrisudhan and Lam, Rudy and Xie, Yizheng and Rebain, Daniel and Lindell, David B. and Tagliasacchi, Andrea},
  journal={arXiv preprint arXiv:2611.12716},
  year={2026}
}
```

## 📜 License

Our code is under the Apache License 2.0 ([LICENSE.md](LICENSE.md)).
The parts that come from 3D Gaussian Splatting keep the Gaussian-Splatting License ([LICENSE_GS.md](LICENSE_GS.md)), which allows non-commercial use only.
