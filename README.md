# Bundesliga AI Hackathon · Player pose classification

Five Bocconi University BAI students built a classifier for the 2025 Bundesliga Hackathon’s **Player Pose Classification for Media Day Archive** challenge. The DFL, AWS and EintrachtTech asked teams to automate a photo editor’s sorting task. A player with crossed arms, for example, has five possible labels depending on camera angle. This project combines the photograph, its silhouette and estimated depth to predict one of 17 pose categories. [Competition brief and terms](https://www.bundesliga.com/de/bundesliga/news/zusatzliche-teilnahmebedingungen-fur-die-dfl-challenges-im-rahmen-des-bundesliga-hackathon-31084)

## How a photograph becomes a prediction

```mermaid
flowchart LR
    A["Input photograph (BGR)"] --> R["Convert to RGB and letterbox"]
    R --> M["Foreground mask from thresholding and GrabCut"]
    A --> D["Depth Anything V2 (PyTorch)"]
    D --> N["Normalize relative depth and letterbox"]
    R --> S["Stack R, G, B, mask and depth"]
    M --> S
    N --> S
    S --> F["Trainable 1 × 1 convolution: 5 channels to 3"]
    F --> B["Backbone-specific preprocessing and Keras CNN"]
    B --> H["Global average pooling and dropout"]
    H --> Y["Softmax over 17 poses"]
```

The default input is 224 × 224 pixels. Segmentation runs on the photograph’s content area, with face and contour cues to initialize GrabCut. Foreground pixels are 255 and padded mask pixels are zero. The depth branch estimates relative depth from the original BGR photograph, rescales and smooths each map, and applies the same padding. The five aligned channels enter the classifier as float32 values on the 0–255 scale.

**Training.** The trainable 1 × 1 convolution lets an ImageNet-initialized backbone learn from all five channels. The trainer defaults to MobileNetV2 and also supports ResNet50 and EfficientNetB0. The default head uses global average pooling, 20% dropout and a 17-way softmax. Training uses categorical cross-entropy, Adam at 0.001, batches of 32 and up to 15 epochs. A seeded player-level split (seed 42, target validation fraction 20%) keeps all photographs of a player together. Rotation and zoom apply to all five training channels. Horizontal flips would reverse the meaning of left/right labels and are excluded. [Training settings](config.txt) · [Trainer](src/trainer.py)

## Pose categories

The integer is the softmax output index. Directory names must match the class map. [Machine-readable class map](config/class_indices.json)

| Index | Pose | Index | Pose |
|---:|---|---:|---|
| 0 | `celebration` | 9 | `hands_on_hips_45_degree_right` |
| 1 | `crossed_arms_45_degree_left` | 10 | `hands_on_hips_90_degree_left` |
| 2 | `crossed_arms_45_degree_right` | 11 | `hands_on_hips_90_degree_right` |
| 3 | `crossed_arms_90_degree_left` | 12 | `head_shot` |
| 4 | `crossed_arms_90_degree_right` | 13 | `hero` |
| 5 | `crossed_arms_frontal` | 14 | `holding_ball` |
| 6 | `full_body` | 15 | `holding_ball_45_degree_left` |
| 7 | `half_body` | 16 | `holding_ball_45_degree_right` |
| 8 | `hands_on_hips_45_degree_left` | | |

## Historical results and current verification

| Experiment | Recorded validation result | Interpretation |
|---|---|---|
| SageMaker training notebook | **90.24%** best logged accuracy, epoch 6 | The saved configuration enabled RGB and depth and disabled segmentation. [Notebook source](notebooks/full_training_pipeline.ipynb) |
| Separate SageMaker evaluation notebook | **81.71%** accuracy and **0.8209** weighted F1 | This notebook trained its own model before evaluating it. The metrics were logged before a later cell error. [Notebook source](notebooks/model_evaluation.ipynb) |
| Seven-epoch local run | **26.83%** best validation categorical accuracy, epoch 6, with **56.10%** top-three accuracy at that epoch | The seven recorded epochs can be plotted directly from the published aggregate history. [History](docs/history/local_training_history.json) · [Results notebook](notebooks/results.ipynb) |

The two SageMaker figures were checked against the original saved outputs. They are historical validation measurements from separate experiments. No official competition score or ranking was verified. The current pipeline has been exercised end to end on synthetic inputs. Its accuracy on an independent set of licensed football photographs remains unmeasured. Changes in player overlap, backgrounds, mask quality and depth preprocessing limit comparisons across the three runs. [Evidence and limitations](docs/REPOSITORY_AUDIT.md)

## Install and test on CPU

Use 64-bit CPython 3.12. Run the following in a terminal at the repository root.

```powershell
# Windows PowerShell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux
python3.12 -m venv .venv
source .venv/bin/activate
```

```shell
python -m pip install -r requirements-dev.txt
python -m pip install -r torch_requirements.txt
python -m pip check
python -m pytest -q
```

The 16 tests construct synthetic inputs, including 34 generated photographs covering every pose and two invented players. They exercise player-disjoint splitting, all three backbones, checkpoint loading, full validation and parity between raw-image and saved-channel predictions. The end-to-end test uses a stand-in depth estimator and a randomly initialized backbone. GitHub Actions runs the suite on CPU without fetching datasets or model weights. [Tests](tests) · [Workflow](.github/workflows/tests.yml)

For training or prediction exclusively from processed channels, `requirements.txt` installs the classifier runtime. The additional PyTorch requirements enable raw preprocessing and raw prediction.

### Pretrained depth weights

For the examples below, obtain the official Depth Anything V2 **Small** checkpoint and save it locally as `weights/depth_anything_v2_vits.pth`. Its upstream SHA-256 is `715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378`. The historical configuration defaults to Large (`vitl`), so the examples explicitly select Small. Small weights carry Apache 2.0. Upstream licenses Base, Large and Giant weights under CC BY-NC 4.0. Use the same encoder and checkpoint for preprocessing and raw inference. [Official Small checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/blob/main/depth_anything_v2_vits.pth) · [Upstream licenses](https://github.com/DepthAnything/Depth-Anything-V2#license)

## Reproduce a run with your own images

Use synthetic photographs or images you have independent rights to use. Put each raw image under `dataset/individual_categories/<pose>/`. The reader derives the player group from the filename. For example, `celebration/CLUB_example_player_c_2324.png` represents an invented player. Provide each configured class and enough distinct players for both partitions. The repository includes code, notebook source, labels and aggregate history. The DFL’s terms reserve the event photographs for the challenge and prohibit sharing them. [Data and licensing terms](https://www.bundesliga.com/de/bundesliga/news/zusatzliche-teilnahmebedingungen-fur-die-dfl-challenges-im-rahmen-des-bundesliga-hackathon-31084)

```shell
python preprocess.py --raw dataset/individual_categories --output dataset/processed_v2 --encoder vits --weights weights/depth_anything_v2_vits.pth --device cpu
python -m src.trainer --dataset dataset/processed_v2 --run models/runs/pose-01 --backbone mobilenetv2
python -m src.evaluate --model models/runs/pose-01/best.keras --dataset dataset/processed_v2 --output reports/pose-01
```

Keras fetches ImageNet weights on the first pretrained training run. Pass `--no-pretrained` to train with a random classifier backbone. Paths in `config.txt` resolve relative to the config file. Set `BUNDESLIGA_CONFIG` to select a different config. The processed loader accepts suffix and prefix triplets as well as separate R/G/B/mask/depth planes. [Data loader](src/data_loader/dataset_builder.py)

Training writes the class order, player split, preprocessing fingerprint and configuration alongside the checkpoints. `best.keras` tracks validation categorical accuracy. `final.keras` contains the end-of-training model after early stopping restores the best validation-loss weights when applicable. Evaluation reads the saved validation IDs and emits accuracy, weighted precision/recall/F1, class support and a confusion matrix. To score a separately held-out labeled tree, add `--external --dataset path/to/holdout`. Keep each run and report in a new directory. [Evaluation command](src/evaluate.py)

### Predict from a photograph or processed channels

These examples use the checkpoint produced above. Replace the invented sample with a local image or a `class/stem` present in your processed tree.

```shell
python -m src.predict --model models/runs/pose-01/best.keras --image dataset/individual_categories/celebration/CLUB_example_player_c_2324.png --encoder vits --weights weights/depth_anything_v2_vits.pth --device cpu --top 3
python -m src.predict --model models/runs/pose-01/best.keras --dataset dataset/processed_v2 --sample celebration/CLUB_example_player_c_2324 --top 3
```

Both commands return JSON with pose names and probabilities in descending order. Raw prediction checks the recorded preprocessing format, dimensions, encoder and weight digest. For older models without preprocessing provenance, use their matching processed inputs and class order. [Prediction command](src/predict.py)

## Original team and licensing

| Bocconi team member | Recorded contribution |
|---|---|
| Hugo Arsénio | Led model training |
| Sebastian Greenhalgh | Supported model training and data preparation |
| Ramiro Pascual | Led model architecture |
| Lev Svetlichnyi | Supported model architecture |
| Dan Anghel | Led data preparation |

The original repository credits these five contributors and licenses the team software under MIT, with Hugo Arsénio’s copyright notice. The Depth Anything V2 implementation and its upstream components carry separate notices. Classifier checkpoints, competition submissions and media are excluded from this publication. [Original team repository](https://github.com/Hugo132645/Bundesliga_AI_hackathon) · [Team license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
