# Physics-Based Fog Augmentation for Robust Monocular Depth Estimation

Code and results for a controlled study on **Virtual KITTI 2** that asks whether synthetic fog has to follow the scene depth to make a monocular depth network more robust in bad weather.

We fine-tune **MiDaS small** under seven weather-augmentation settings (M0 to M6), with three seeds each. Every model is tested on a held-out scene under twelve conditions. These include the fog and rain rendered by the simulator itself, which are never used for training.

**Main finding.** Fog rendered with Koschmieder's law from the ground-truth depth (M5) lowers the absolute relative error (AbsRel) on the simulator's rendered fog by **17.9%** compared with clear-only fine-tuning (95% block-bootstrap interval 14.0% to 21.9%). The 2D fog filter of Albumentations makes it 5.2% worse, and none of the augmentations helps on rendered rain. The whole study runs on a single laptop GPU with 4 GB of memory.

## Results

AbsRel (lower is better) on the three rendered test sets of Scene 20 (837 frames each), as the mean ± standard deviation over three seeds. M0 is a single pretrained model, so it has no spread.

| Model | Training weather | Rendered clear | Rendered fog | Rendered rain |
|:--|:--|:--:|:--:|:--:|
| M0 | none (pretrained) | 0.2589 | 0.2143 | 0.1987 |
| M1 | clear only | 0.1949 ± 0.0020 | 0.2181 ± 0.0082 | **0.1546 ± 0.0035** |
| M2 | 2D fog | 0.2016 ± 0.0029 | 0.2294 ± 0.0039 | 0.1634 ± 0.0024 |
| M3 | 2D rain | 0.1840 ± 0.0027 | 0.2060 ± 0.0053 | 0.1610 ± 0.0044 |
| M4 | 2D fog or 2D rain | 0.1903 ± 0.0012 | 0.2139 ± 0.0011 | 0.1692 ± 0.0008 |
| M5 | physics-based fog | 0.1899 ± 0.0007 | **0.1791 ± 0.0055** | 0.1574 ± 0.0016 |
| M6 | physics-based fog or 2D rain | **0.1815 ± 0.0003** | 0.1823 ± 0.0033 | 0.1652 ± 0.0022 |

Other results:

- The improvement of M5 on rendered fog holds for every seed and in every distance range (below 20 m, 20 to 40 m and 40 to 80 m).
- Weather augmentation does not cost accuracy in clear weather. M3, M4, M5 and M6 are all better than M1 on the clear test images.
- The largest gains on synthetic test sets appear when the training and test weather come from the same filter, and these gains transfer poorly to other weather types.

The files behind every table and figure of the study are in [`outputs/`](outputs).

## Experimental design

| Model | Fine-tuned | Weather added during training |
|:--|:--:|:--|
| M0 | no | none, pretrained MiDaS small |
| M1 | yes | none, clear-only control |
| M2 | yes | 2D fog (Albumentations `RandomFog`) on 50% of samples |
| M3 | yes | 2D rain (Albumentations `RandomRain`) on 50% of samples |
| M4 | yes | 2D fog or 2D rain, 25% of samples each |
| M5 | yes | physics-based fog on 50% of samples |
| M6 | yes | physics-based fog or 2D rain, 25% of samples each |

For a given seed, all variants see the same frames in the same order with the same flips and colour jitter, so the weather is the only difference between them.

**Data split (by scene, so no frames leak between splits)**

| Split | Scenes | Conditions | Cameras | Frames |
|:--|:--|:--|:--|--:|
| Training | 01, 02, 18 | clone, morning, sunset, overcast, 15/30 degrees left and right | 0 and 1 | 16,304 |
| Validation | 06 | clone, fog, rain | 0 | 3 × 270 |
| Test | 20 | clone, fog, rain | 0 | 3 × 837 |

The rendered fog and rain versions of the training scenes are left out on purpose, so the rendered weather is never seen in training.

**Test conditions (names as used in the result files)**

| Name | Condition |
|:--|:--|
| `VK_Clear`, `VK_Fog_3D`, `VK_Rain_3D` | clear, fog and rain rendered by the Virtual KITTI 2 simulator |
| `Synth_Fog_Light`, `Synth_Fog_Med`, `Synth_Fog_Heavy` | Albumentations `RandomFog` at three strengths |
| `Synth_Rain_Light`, `Synth_Rain_Med`, `Synth_Rain_Heavy` | Albumentations `RandomRain` (drizzle, heavy, torrential) |
| `Phys_Fog_V200`, `Phys_Fog_V100`, `Phys_Fog_V50` | physics-based fog at a visibility of 200, 100 and 50 m |

## Repository structure

```text
.
├── final_script.ipynb      # complete pipeline: data, training, testing, statistics and figures
├── outputs/                # results of the reported run (model checkpoints not included)
│   ├── config.json         # every setting of the reported run
│   ├── figures/            # all figures as PNG files
│   └── ...                 # result tables (CSV) and LaTeX tables, described below
└── VKITTI2/                # the dataset, not included (see Getting started)
```

## Getting started

### Requirements

- An NVIDIA GPU with at least 4 GB of memory is recommended. All results were produced on a GeForce RTX 2050 laptop GPU.
- About 8 GB of disk space for the dataset (RGB and depth) and about 12 GB for the frame cache that the notebook builds on the first run. If there is not enough space, the notebook reads the original files instead, which is slower.
- Tested with Python 3.14.6, PyTorch 2.14.0 (CUDA 12.6), timm 1.0.31, Albumentations 2.0.8, OpenCV 5.1.0 and NumPy 2.4.6.

### Installation

```bash
git clone https://github.com/usman-academia/physics-fog-depth.git
cd physics-fog-depth

python -m venv .venv
source .venv/bin/activate

# Install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install torch torchvision
pip install timm albumentations==2.0.8 opencv-python-headless numpy pandas scipy \
            matplotlib seaborn tqdm psutil jupyter
```

Albumentations is pinned because its `RandomFog` and `RandomRain` transforms define the 2D weather of M2, M3 and M4.

### Dataset

1. Download `vkitti_2.0.3_rgb.tar` and `vkitti_2.0.3_depth.tar` from the [official Virtual KITTI 2 page](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/).
2. Extract both archives into a folder named `VKITTI2` next to the notebook:

```text
VKITTI2/
├── vkitti_2.0.3_rgb/Scene01/clone/frames/rgb/Camera_0/rgb_00000.jpg
└── vkitti_2.0.3_depth/Scene01/clone/frames/depth/Camera_0/depth_00000.png
```

The notebook finds the scenes, conditions and cameras by itself, so the top-level folder names do not matter as long as the original `SceneXX`, condition and `Camera_X` folders are kept.

## Reproducing the results

1. Open `final_script.ipynb` in Jupyter or VS Code and run all cells.
2. Paths are resolved relative to the notebook. The dataset is read from `./VKITTI2`, results are written to `./outputs` and the frame cache to `./frame_cache`.
3. On the first run the pretrained MiDaS small weights are downloaded through PyTorch Hub (`intel-isl/MiDaS`), so an internet connection is needed.

`outputs/config.json` records every setting of the reported run, including early stopping with a patience of 8 epochs. This repository already contains the results of that run, so move or rename `outputs/` before training from scratch to keep the new results separate.

**Resuming.** If the notebook stops, run it again. Finished runs are skipped and an interrupted run continues from its last finished epoch.

**Smoke test.** Set `"QUICK_DEBUG_MODE": True` in the configuration cell for a short test run (64 training images, 2 epochs, 1 seed). It writes to separate `outputs_debug` and `frame_cache_debug` folders.

**Run time.** On the RTX 2050, the 18 fine-tuning runs took 14.8 GPU hours in total and the full pipeline, including caching, testing and plotting, took about 20 hours.

**Kaggle.** The notebook also detects a Kaggle environment. Add a copy of Virtual KITTI 2 as an input dataset (the notebook searches `/kaggle/input` for it), turn on a GPU and internet access, and run all cells.

## Method summary

**Physics-based fog.** Fog is added with the atmospheric scattering model

$$I(x) = J(x)\,t(x) + A\,\bigl(1 - t(x)\bigr), \qquad t(x) = e^{-\beta d(x)}, \qquad \beta = \frac{3.912}{V},$$

where $J$ is the clear image, $d$ the ground-truth depth, $A$ the airlight and $V$ the visibility at which contrast drops to 2%. During training, $V$ is drawn log-uniformly between 40 and 400 m, and $A$ uniformly between 0.70 and 0.95 with a small per-channel tint. Half of the fogged samples get patchy fog, and sky pixels are treated as very distant. Only the image changes and the depth label stays the same.

**Model and loss.** MiDaS small v2.1 (21.3 M parameters) with its final ReLU replaced by a Softplus. The loss is the scale-and-shift-invariant MSE on median-normalised inverse depth plus 0.5 times a gradient-matching term over four scales.

**Training.**
- AdamW with a learning rate of 1e-5 for the encoder and 1e-4 for the decoder.
- One epoch of linear warm-up, then cosine decay.
- Effective batch of 64 (8 images × 8 accumulation steps), with frozen batch-normalisation statistics and mixed precision.
- Exponential moving average of the weights (decay 0.995).
- 4,000 random frames per epoch, at most 25 epochs, and early stopping with a patience of 8.
- The best epoch is chosen by the mean validation AbsRel over the clear, fog and rain images of Scene 06.

**Evaluation.**
- Every prediction is aligned to the ground truth with a per-image least-squares scale and shift in inverse depth, and depth is capped at 80 m.
- Metrics: AbsRel, SqRel, RMSE, RMSE log, δ1 to δ3, scale-invariant log error and log10 error, AbsRel by distance range, and the mean corruption error relative to M1.
- Models are compared with M1 frame by frame using a circular block bootstrap (blocks of 20 frames, 5,000 resamples).

## Outputs

| File | Contents |
|:--|:--|
| `config.json` | full configuration of the reported run |
| `efficiency_and_environment.json` | parameters, FLOPs, inference latency, GPU hours and library versions |
| `benchmark_results_raw.csv` | every metric for every model, seed and test set |
| `benchmark_results_mean.csv`, `benchmark_results_std.csv` | the same, as mean and standard deviation over seeds |
| `absrel_mean_std_table.csv` | AbsRel as mean ± std, models by test sets |
| `eval_<model>_seed<k>.csv` | metrics of one run on all twelve test sets |
| `perimage_<model>_seed<k>.csv` | metrics for every test frame, used for the paired statistics |
| `curve_<model>_seed<k>.csv` | pixel-level AbsRel in 5 m distance bins |
| `history_<model>_seed<k>.csv` | training and validation log for every epoch (M1 to M6) |
| `range_stratified_absrel.csv` | AbsRel for near, middle and far pixels |
| `weather_gap_table.csv` | AbsRel under each condition minus AbsRel on clear images |
| `robustness_summary.csv` | corruption errors per weather family and mCE |
| `significance_vs_reference.csv` | paired differences to M1 with 95% bootstrap intervals and Wilcoxon tests |
| `training_summary_per_run.csv`, `training_summary_mean_std.csv` | epochs run, best epoch, convergence and GPU hours |
| `paper_tables.tex`, `paper_table_robustness.tex`, `paper_table_training.tex` | LaTeX tables generated by the notebook |
| `figures/` | weather examples, training curves, benchmark bars, error by distance, qualitative depth maps, corruption errors and the forest plot |

Model checkpoints are not included because of their size (about 82 MB each).

## Citation

The accompanying paper has not been published yet. Until it is, please cite this repository:

```bibtex
@misc{khan2026physicsfog,
  title        = {Physics-Based Fog Augmentation for Robust Monocular Depth Estimation:
                  A Controlled Study on Virtual KITTI 2},
  author       = {Khan, Muhammad Usman and Irteza, Syed Ali},
  year         = {2026},
  howpublished = {\url{https://github.com/usman-academia/physics-fog-depth}}
}
```

If you use Virtual KITTI 2, please also cite the dataset as its licence requires.

## License

The code is released under the license in [`LICENSE`](LICENSE).

Virtual KITTI 2 is owned by Naver Corporation and distributed under the [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) licence. It is not included in this repository. The figures that show Virtual KITTI 2 frames (`figures/01_weather_samples.png` and `figures/06_qualitative_depth_comparison_*.png`) are derived from the dataset and are shared under the same licence.

The pretrained MiDaS weights are downloaded at run time from [intel-isl/MiDaS](https://github.com/isl-org/MiDaS) and are subject to their own licence.

## Authors

Muhammad Usman Khan (Department of Computing) and Syed Ali Irteza (Department of Electrical Engineering), Institute of Space Technology, Islamabad, Pakistan.

For questions or problems, please open an issue.
