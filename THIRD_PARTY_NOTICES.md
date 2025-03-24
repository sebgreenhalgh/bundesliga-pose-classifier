# Third-party notices

The Bundesliga team's pose-classification software carries Hugo Arsénio's MIT copyright notice in the root license. The code below has its own licensing and upstream attribution. [Team license](LICENSE)

| Component | Origin and license |
|---|---|
| Depth Anything V2 | Lihe Yang and collaborators. The vendored PyTorch source uses Apache 2.0. This copy uses a local utilities package name and moves input tensors to the selected model's device. [Upstream source](https://github.com/DepthAnything/Depth-Anything-V2/tree/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf) · [Apache 2.0](LICENSE_depth.txt) |
| DINOv2 and vision-transformer layers | Copyright Meta Platforms, Inc. and affiliates. Original source headers and their DINO and timm references are retained. The local patch-embedding comment specifies height and width. [DINOv2](https://github.com/facebookresearch/dinov2) · [Apache 2.0](LICENSE_depth.txt) · [timm license and Ross Wightman's notice](LICENSES/timm.txt) |
| DPT and MiDaS | The depth fusion blocks and image transforms share code with Intel ISL's DPT and MiDaS. [DPT license](LICENSES/DPT.txt) · [MiDaS license](LICENSES/MiDaS.txt) |
| Keras | Historical versions of the training wrapper adapt Keras training and epoch-iterator code. Copyright the Keras authors. The maintained trainer calls the public Keras API. [Keras 3.9 source and license](https://github.com/keras-team/keras/tree/v3.9.0) · [Apache 2.0](LICENSE_depth.txt) |

Pretrained model files are obtained separately. Depth Anything V2 Small is released under Apache 2.0. Base, Large and Giant use CC BY-NC 4.0. TensorFlow/Keras, PyTorch, OpenCV and the remaining Python packages are separately installed dependencies. [Upstream checkpoint licensing](https://github.com/DepthAnything/Depth-Anything-V2#license)
