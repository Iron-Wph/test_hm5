# Ubuntu 一键运行方案：toy.mp4 新视图合成实验

本目录提供一个可在 Ubuntu 上运行的实验脚本，用于完成课程项目要求：

- 使用 `toy.mp4` 作为输入数据。
- 将视频帧划分为训练集、验证集、测试集，比例约 `60:20:20`。
- 至少比较两类拓扑/架构：`NeRF` 类方法和 `3D Gaussian Splatting` 类方法。
- 输出 `PSNR / SSIM / LPIPS` 指标、渲染结果、训练耗时和结果汇总表。
- 保留创新性设计：视角均衡划分、验证/测试双评估、质量与效率联合比较。

## 1. 文件说明

```text
run_toy_nvs.sh                 一键主脚本
scripts/make_splits.py         生成 60:20:20 划分和 Nerfstudio 数据集
scripts/summarize_metrics.py   汇总 ns-eval 输出为 CSV/Markdown 表格
README.md                      本说明文档
```

运行完成后会生成：

```text
data/toy_processed/            ns-process-data 生成的位姿与图像
data/toy_val_dataset/          训练集 + 验证集，验证帧命名为 eval_*
data/toy_test_dataset/         训练集 + 测试集，测试帧命名为 eval_*
outputs/                       Nerfstudio 训练输出与 config.yml
results/                       ns-eval 指标 JSON 和渲染图
reports/split_manifest.csv     每一帧属于 train/val/test 的清单
reports/metrics_summary.csv    指标汇总表
reports/metrics_summary.md     Markdown 指标表
logs/                          处理、训练、评估日志
```

## 2. 推荐环境

推荐配置：

- Ubuntu 22.04 或 24.04
- NVIDIA GPU，建议 8GB 显存以上
- 已安装 NVIDIA 驱动
- 已安装 Conda / Miniconda / Mambaforge

Nerfstudio 官方说明中，Linux 是推荐环境；`ns-process-data` 需要 `COLMAP` 和 `FFmpeg`，`ns-eval` 用于载入 checkpoint 并输出评估 JSON。

参考文档：

- Nerfstudio 安装：https://docs.nerf.studio/quickstart/installation.html
- 训练模型：https://docs.nerf.studio/quickstart/first_nerf.html
- 数据处理：https://docs.nerf.studio/reference/cli/ns_process_data.html
- 训练 CLI：https://docs.nerf.studio/reference/cli/ns_train.html
- 评估 CLI：https://docs.nerf.studio/reference/cli/ns_eval.html

### 2.1 Conda 环境完整安装指令

以下命令适用于一台干净的 Ubuntu 机器。建议先确认 NVIDIA 驱动正常：

```bash
nvidia-smi
```

如果 `nvidia-smi` 能显示显卡型号和驱动版本，再继续安装系统依赖：

```bash
sudo apt update
sudo apt install -y wget git ffmpeg colmap build-essential ninja-build
```

安装 Miniconda。如果系统已经有 Conda / Miniconda / Mambaforge，可以跳过这一段：

```bash
cd /tmp
wget -O Miniconda3-latest-Linux-x86_64.sh \
  https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

bash Miniconda3-latest-Linux-x86_64.sh -b -p "$HOME/miniconda3"
"$HOME/miniconda3/bin/conda" init bash
source "$HOME/.bashrc"

conda config --set auto_activate_base false
conda --version
```

创建本项目使用的 Conda 环境：

```bash
conda create -n nerf-toy -y python=3.8
conda activate nerf-toy

python -m pip install --upgrade pip setuptools wheel
```

安装 PyTorch、CUDA Toolkit、tiny-cuda-nn 和 Nerfstudio：

```bash
python -m pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 \
  --extra-index-url https://download.pytorch.org/whl/cu118

conda install -y -c "nvidia/label/cuda-11.8.0" cuda-toolkit

python -m pip install ninja
python -m pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
python -m pip install nerfstudio
```

检查 Python、CUDA 和 Nerfstudio 是否安装成功：

```bash
python - <<'PY'
import torch

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY

ffmpeg -version
colmap -h
ns-process-data --help
ns-train --help
ns-eval --help
```

如果已经按以上方式手动安装完成，后续运行主脚本时可以不加 `--setup`：

```bash
conda activate nerf-toy
bash run_toy_nvs.sh --video data/toy.mp4 --quick
```

如果只安装了 Conda，还没有安装本项目依赖，也可以让主脚本自动完成环境安装：

```bash
bash run_toy_nvs.sh --setup --video data/toy.mp4 --quick
```

## 3. 最快试跑

如果 Ubuntu 还没有 Conda，或还没有创建 `nerf-toy` 环境，先按上面的“Conda 环境完整安装指令”执行。

把 `toy.mp4` 放到 `data/toy.mp4`：

```bash
mkdir -p data
cp /path/to/toy.mp4 data/toy.mp4
```

首次运行可使用快速模式：

```bash
bash run_toy_nvs.sh --setup --video data/toy.mp4 --quick
```

`--quick` 会使用：

```text
抽帧目标：120 帧
每个训练任务：1000 iteration
模型：nerfacto,splatfacto
评估：validation 和 test 都运行
```

快速模式适合检查环境、数据处理和命令链路是否正常；正式报告不要只使用快速模式结果。

## 4. 正式实验运行

正式实验建议：

```bash
bash run_toy_nvs.sh --video data/toy.mp4 --frames 300 --iters 7000
```

如果显存和时间足够，可以提高迭代数：

```bash
bash run_toy_nvs.sh --video data/toy.mp4 --frames 500 --iters 30000
```

只跑验证集：

```bash
bash run_toy_nvs.sh --video data/toy.mp4 --val-only
```

只跑测试集：

```bash
bash run_toy_nvs.sh --video data/toy.mp4 --test-only
```

只跑一个模型：

```bash
bash run_toy_nvs.sh --video data/toy.mp4 --models nerfacto
bash run_toy_nvs.sh --video data/toy.mp4 --models splatfacto
```

## 5. 脚本做了什么

主脚本执行以下流程：

```text
1. 检查 Ubuntu 工具链：python3、ffmpeg、colmap、ns-process-data、ns-train、ns-eval
2. 调用 ns-process-data video 处理 toy.mp4，抽帧并使用 COLMAP 估计相机位姿
3. 使用 scripts/make_splits.py 生成 60:20:20 数据划分
4. 分别构造 validation dataset 和 test dataset
5. 对 nerfacto 和 splatfacto 分别训练
6. 使用 ns-eval 输出 PSNR、SSIM、LPIPS 等指标
7. 使用 scripts/summarize_metrics.py 汇总指标表
```

## 6. 为什么要生成两个评估数据集

Nerfstudio 的 `filename` 评估模式使用文件名中的 `train` 和 `eval` 区分训练帧与评估帧。为了保留课程要求的 `train/val/test = 60/20/20`，脚本生成两个数据集：

```text
toy_val_dataset:
  train_* = 60% 训练帧
  eval_*  = 20% 验证帧

toy_test_dataset:
  train_* = 同一批 60% 训练帧
  eval_*  = 20% 测试帧
```

这样可以分别得到验证集指标和测试集指标。缺点是默认会对每个模型训练两次：一次面向验证评估，一次面向测试评估。好处是流程简单、评估集不会进入训练。

## 7. 数据划分创新点

脚本默认使用 `interleaved` 视角均衡划分：

```text
第 1-3 帧：train
第 4 帧：val
第 5 帧：test
然后重复
```

这样每个子集都覆盖完整拍摄路径，比“前 60% 训练、中间 20% 验证、最后 20% 测试”更适合环绕玩具拍摄的视频。连续切分容易导致测试集集中在视频末尾视角，使模型面对的不是“新视图合成”而是“外推到另一段轨迹”。

如果课程要求必须按时间连续切分，可以单独运行：

```bash
bash run_toy_nvs.sh \
  --video data/toy.mp4 \
  --frames 300 \
  --iters 7000 \
  --split-strategy sequential
```

## 8. 输出结果怎么看

核心结果文件：

```text
reports/metrics_summary.md
reports/metrics_summary.csv
reports/split_manifest.csv
results/*_eval.json
results/renders/
```

指标解释：

```text
PSNR  越高越好，反映像素级重建质量
SSIM  越高越好，反映结构相似性
LPIPS 越低越好，更接近感知质量
```

报告中建议同时比较：

```text
模型质量：PSNR / SSIM / LPIPS
效率：训练时间、渲染时间
主观质量：边缘是否破碎、背景是否漂浮、纹理是否模糊、是否有透明伪影
```

## 9. 报告建议结构

可以直接按以下结构写：

```text
1. 引言
   - 新视图合成任务定义
   - toy.mp4 数据来源与问题特点
   - NeRF 与 3DGS 的比较意义

2. 数据集与技术
   - Ubuntu 环境
   - FFmpeg / COLMAP / Nerfstudio
   - 抽帧数量与 60:20:20 划分方式

3. 方法论
   - nerfacto：NeRF 类连续隐式表示
   - splatfacto：3D Gaussian Splatting 类显式高斯表示
   - 训练参数、评估指标、实验矩阵

4. 结果
   - metrics_summary 表格
   - validation 与 test 指标
   - 渲染结果截图
   - 伪影、真实感和速度比较

5. 总结
   - 最佳模型推荐
   - 失败案例分析
   - 后续改进：运动 mask、自适应抽帧、更高分辨率训练
```

## 10. 常见问题

### 10.1 找不到 toy.mp4

确认文件存在：

```bash
ls -lh data/toy.mp4
```

或显式传入路径：

```bash
bash run_toy_nvs.sh --video /absolute/path/to/toy.mp4
```

### 10.2 COLMAP 位姿失败

如果终端出现类似信息：

```text
Can't satisfy requested number of frames. Extracting all frames.
COLMAP matched 2 images
COLMAP only found poses for 0.24% of the images. This is low.
ValueError: Only 2 posed frame(s) were found in transforms.json
```

含义是：视频虽然抽出了很多图像，但 COLMAP 只成功恢复了极少数图像的相机位姿。后续训练只能使用有位姿的图像，所以脚本无法继续做 `60:20:20` 数据划分。

不要优先把帧数继续加大。对于只有几百帧的视频，传入 `--frames 800` 可能接近“使用所有帧”，会把模糊帧、重复帧、曝光突变帧也全部交给 COLMAP，反而降低匹配质量。

建议先清理旧的处理结果，降低抽帧数量后重跑：

```bash
bash run_toy_nvs.sh \
  --video data/toy.mp4 \
  --frames 200 \
  --clean-process \
  --quick
```

如果仍然只能匹配很少图像，再把帧数降到 120，并尝试 exhaustive matcher：

```bash
bash run_toy_nvs.sh \
  --video data/toy.mp4 \
  --frames 120 \
  --clean-process \
  --colmap-matcher exhaustive \
  --quick
```

如果当前 Nerfstudio 版本的参数名不同，先查看帮助：

```bash
ns-process-data video --help
```

然后把该版本实际支持的参数通过 `--process-extra` 传给 `ns-process-data`：

```bash
bash run_toy_nvs.sh --video data/toy.mp4 --frames 120 --clean-process --process-extra "这里填实际参数" --quick
```

常见原因：

```text
视频太模糊
画面重复过多
玩具表面纹理太少
拍摄路径太短
反光或动态遮挡严重
```

建议：

```text
先把抽帧数量控制在 120-300，而不是直接使用所有帧
重新拍摄：绕物体一圈，速度稳定，避免大幅运动模糊
保证背景有一定纹理，帮助 COLMAP 匹配
避免纯白背景、纯黑背景、强反光和快速转动
```

### 10.3 显存不足

先快速试跑：

```bash
bash run_toy_nvs.sh --video data/toy.mp4 --quick
```

或者只跑一个模型：

```bash
bash run_toy_nvs.sh --video data/toy.mp4 --models splatfacto --iters 3000
```

### 10.4 训练太慢

建议先跑：

```bash
bash run_toy_nvs.sh --video data/toy.mp4 --models splatfacto --frames 200 --iters 3000
```

`splatfacto` 通常更适合展示速度优势；`nerfacto` 更适合作为 NeRF 类基线。

## 11. 最终提交清单

建议提交：

```text
实验报告 PDF
reports/metrics_summary.csv
reports/split_manifest.csv
关键测试视角渲染图
训练命令与环境说明
伪影分析截图
```

报告结论建议不要只看单一指标。若 `splatfacto` 的指标接近 `nerfacto` 且训练/渲染更快，可推荐 `splatfacto` 作为实用方案；若 `nerfacto` 在边缘、遮挡或细节上更稳定，则说明它质量更优但效率较低。
