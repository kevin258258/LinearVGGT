# LinearVGGT 傻瓜式完整复现指南（Step-by-Step）

> 本文档面向第一次接触本仓库/压缩包的读者（如课程助教或评审老师），所有命令均与代码逐项核对，**按顺序复制粘贴即可完整复现**报告与答辩 PPT 中的全部核心结果。

---

## 0. 先选路线：你想复现什么？

本仓库（及提交压缩包）已内置训练好的 **44.6 MB（42.5 MiB）旗舰增量权重** [`weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt`](weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt)，无需从零训练即可直接跑通所有质量与速度评测。

| 复现目标 | 推荐路线 | 需下载数据集？ | 显存要求 | 预计耗时 |
| :--- | :--- | :---: | :---: | :---: |
| **验证算子正确性 + 复现端到端加速比（最高千帧）** | **第 1–3 步** | **不需要**（纯合成张量） | ≥ 12 GB（千帧需 80 GB） | **约 5–20 分钟** |
| **复现核心 7 组 + 其余 7 大公开基准零样本评测（表 5–6）** | **第 1–2 步 + 第 4 步** | 需要（核心 5 场景约 3.5 GB；全 8 基准按需下载） | ≥ 24 GB（200 帧需 ~20 GB） | **约 10 分钟**（不含下载） |
| **从零复现频谱分析 + 两阶段无标注蒸馏训练** | **第 1–2 步 + 第 5 步** | 需要（8 个不重合场景，约 7.4 GB） | ≥ 48 GB（推荐 A800 80 GB） | **约 1.8 小时** |
| **重新编译图表、报告与 24 页答辩 PPT** | **第 6 步** | 不需要（基于 `outputs/` 实测 JSON） | 无需 GPU（纯 CPU） | **约 1 分钟** |

---

## 1. 环境准备（一次性，约 3–5 分钟）

### 1.1 软硬件建议
- **系统**：Linux（Ubuntu 20.04 / 22.04 / 24.04）
- **GPU**：NVIDIA Ampere 及以上架构（RTX 3090/4090、A100、A800、H20、H100；需支持 BF16 与 Triton）
- **实测通过环境**：`Python 3.12` + `PyTorch 2.8.0+cu128` + `Triton 3.4.0`（A800-80GB），以及 `PyTorch 2.3.0+cu124`（H20-95GB）

### 1.2 获取代码并进入项目根目录
如果你已经解压了课程提交压缩包，直接 `cd` 进入解压后的目录即可；如果是从 GitHub 拉取：
```bash
git clone https://github.com/kevin258258/LinearVGGT.git
cd LinearVGGT
```

### 1.3 创建虚拟环境并安装依赖
```bash
# 创建并激活隔离环境（也可直接用 conda create -n linearvggt python=3.12）
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 安装 PyTorch + Triton（以 CUDA 12.4 为例；如机器已有对应 CUDA 版 torch 可跳过此行）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 安装项目运行所需的轻量依赖
pip install triton einops scipy matplotlib pillow opencv-python huggingface_hub safetensors
```

### 1.4 固定官方 `facebookresearch/vggt` 源码版本（必做！）
> **为什么必做？** 我们不修改 VGGT 主干源码，仅在运行时替换 24 层全局注意力模块；因此需要把官方 `vggt` 放在 `third_party/vggt` 并锁定在实验使用的精确提交，否则会报 `No module named 'vggt'`。

```bash
mkdir -p third_party
git clone https://github.com/facebookresearch/vggt.git third_party/vggt
git -C third_party/vggt checkout a288dd0f14786c93483e45524328726ab7b1b4ce
```

---

## 2. 下载原版冻结基座 `VGGT-1B` 权重（必做，4.7 GB）

我们的旗舰权重文件（44.6 MB / 42.5 MiB）只存了 **0.79% 的增量参数**（16 层 Bi-Delta + 8 层 16 头 Box-MSA2 路由 + 24 层 LoRA），推理时会自动叠加在冻结的官方 `VGGT-1B` 基座上。

```bash
mkdir -p checkpoints/VGGT-1B

# 如在国内机器下载缓慢或超时，请先取消下面这行注释启用镜像：
# export HF_ENDPOINT=https://hf-mirror.com

python3 -c "
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id='facebook/VGGT-1B',
    filename='model.pt',
    local_dir='checkpoints/VGGT-1B',
)
print('Downloaded:', path)
"
```

确认两个权重文件都已就位：
```bash
ls -lh checkpoints/VGGT-1B/model.pt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt
```
你应该看到：
- `checkpoints/VGGT-1B/model.pt`：约 **4.7G**
- `weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt`：约 **43M**

---

## 3. 快速验证：免数据集复现算子正确性与加速比（表 7 / 图 1, 13）

> 这一步**不需要下载任何数据集**，可以直接验证：
> 1. Bi-Delta 与二维块稀疏 Triton 融合核的数值正确性（对比 PyTorch 参考实现与逐比特一致校验）；
> 2. 不同输入帧数 $N$ 下，LinearVGGT（`K=528` 标准档 / `K=400` 极速档）对比原版 VGGT-1B 的端到端延迟、纯 24 层全局注意力耗时及峰值显存。

### 3.1 单元测试（约 20 秒）
```bash
python3 scripts/test_mesanet_msa2_unit.py
```
看到全部 `PASS` / 无 `AssertionError` 即说明 PyTorch + Triton + CUDA 环境完全健康。

### 3.2 端到端多视角缩放基准测试（按你的显卡显存三选一）

**情况 A：你是 80 GB 显存显卡（如 A800 / A100-80G / H20 / H100）——完整复现到 $N = 1{,}000$ 帧（104 万 Token）**
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 scripts/bench_scaling_n1000.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt \
  --ns-ours 32,100,200,300,400,600,800,1000 \
  --ns-vggt 32,100,200,300,400,600,800,1000 \
  --out-json outputs/eval_v3/repro_scaling_n1000.json
```
> 提示：程序会先跑 bit-exact 分块流式路由校验（`sorted_idx_match=1.000000`），再测 LinearVGGT（共约 4.5 分钟），最后测原版 VGGT-1B（仅 $N=1{,}000$ 单次就需约 12.6 分钟）。每测完一个 $N$ 都会实时落盘到 JSON。

**情况 B：你是 40–48 GB 显卡（如 A100-40G / L40S / RTX 6000）——测到 $N = 400$ 帧（峰值显存 ~34 GB）**
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 scripts/bench_scaling_n1000.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt \
  --ns-ours 32,100,200,300,400 \
  --ns-vggt 32,100,200,300,400 \
  --out-json outputs/eval_v3/repro_scaling_n400.json
```

**情况 C：你是 24 GB 消费级显卡（如 RTX 3090 / 4090）——测到 $N = 200$ 帧（峰值显存 ~20 GB）**
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 scripts/bench_scaling_n1000.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt \
  --ns-ours 32,100,200 \
  --ns-vggt 32,100,200 \
  --out-json outputs/eval_v3/repro_scaling_n200.json
```

### 3.3 预期结果对照表（A800-80GB 实测参考）
| 视图数 $N$ | 原版 VGGT-1B（端到端 / 全局 24 层） | LinearVGGT `K=528`（端到端加速 / 全局加速） | LinearVGGT `K=400`（端到端加速 / 全局加速） | 峰值显存（原版 / Ours） |
| :---: | :---: | :---: | :---: | :---: |
| `32` | 1.77 s / 0.87 s | 1.40 s（1.26× / 1.67×） | 1.44 s（1.23× / 1.58×） | 9.4 / 9.2 GB |
| `200` | 33.33 s / 27.78 s | 9.14 s（3.65× / 7.45×） | 8.86 s（3.76× / 8.29×） | 19.5 / 20.2 GB |
| `400` | 121.29 s / 110.11 s | 19.04 s（6.37× / 13.63×） | 18.36 s（6.61× / 15.13×） | 32.5 / 34.1 GB |
| `1,000` | 757.87 s / 728.76 s | **55.38 s（13.68× / 27.53×）** | **52.12 s（14.54× / 31.67×）** | 71.6 / 75.6 GB |

---

## 4. 复现全部 7 组及全 8 大基准零样本质量评测（表 5–6 / 图 11）

> 这一步使用同一套代码、完全相同的采样步长（exact strides）和统一的 Sim(3) 对齐协议，无删减地评估全部 7 组基准（含 200 帧长闭环、弱纹理白墙、动态行人）。

### 4.1 下载并整理 5 个公开评测场景（一次性，约 3.5 GB）
```bash
mkdir -p data/raw data/eval/tum data/eval/7scenes/heads

# 1) 下载 4 个 TUM RGB-D 评测场景
wget -c -P data/raw https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz
wget -c -P data/raw https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_long_office_household.tgz
wget -c -P data/raw https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_structure_notexture_near.tgz
wget -c -P data/raw https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_xyz.tgz

# 2) 下载 1 个 7-Scenes 评测场景 (heads)
wget -c -O data/raw/7scenes_heads.zip http://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/heads.zip

# 3) 解压到 data/eval/
for f in data/raw/rgbd_dataset_*.tgz; do
  tar -xzf "$f" -C data/eval/tum/
done
unzip -q -o data/raw/7scenes_heads.zip -d data/eval/7scenes/
unzip -q -o data/eval/7scenes/heads/seq-01.zip -d data/eval/7scenes/heads/

# 4) 生成标准化的紧凑评测目录 data/eval_compact/（与报告完全一致的匹配帧序列，约 670 MB）
python3 scripts/pack_eval_subset.py
```

确认目录完整（应看到 4 个 TUM 目录 + `heads/seq-01`）：
```bash
ls data/eval_compact/tum/ data/eval_compact/7scenes/heads/
```

### 4.2 运行三组零样本全量评测（约 3 分钟完成全部三组！）

**① 先跑原版全稠密 VGGT-1B 基线（若想跳过，可直接用仓库自带的 `outputs/eval_v3/baseline_vggt_a800_7scenes.json` 作为对比基准）**：
```bash
python3 scripts/eval_full_7scenes_unbiased.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --label "VGGT-1B Dense Baseline" \
  --out-json outputs/eval_v3/repro_baseline_vggt.json
```

**② 跑 LinearVGGT 标准档（`K=528`，自动打印与原版的逐项 Δ 差值表）**：
```bash
python3 scripts/eval_full_7scenes_unbiased.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt \
  --density 1.0 --k-max 528 \
  --baseline-json outputs/eval_v3/baseline_vggt_a800_7scenes.json \
  --label "LinearVGGT (K=528)" \
  --out-json outputs/eval_v3/repro_v4_k528.json
```

**③ 用同一个权重文件，免重训直接切换极速档（`K=400`）**：
```bash
python3 scripts/eval_full_7scenes_unbiased.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt \
  --density 1.0 --k-max 400 \
  --baseline-json outputs/eval_v3/baseline_vggt_a800_7scenes.json \
  --label "LinearVGGT (K=400)" \
  --out-json outputs/eval_v3/repro_v4_k400.json
```

**④ 扩展评测其余 7 大公开课程基准（7-Scenes 全 6 场景、NRGBD 9 场景、Replica 8 场景、DTU 22 扫描、MPI-Sintel 14 序列、KITTI、Oxford Spires）**：
```bash
python3 scripts/eval_multi_benchmarks.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt \
  --data-root data/eval_compact \
  --suites 7scenes,nrgbd,replica,dtu,sintel,kitti32,kitti100,oxford32,oxford64 \
  --out-json outputs/eval_v3/repro_multi_benchmarks.json

# 汇总全部八大基准 81 组序列宏平均（对应报告表 5–6 与附录表 8–12）
python3 scripts/summarize_all_8_benchmarks.py
```

### 4.3 预期输出对照表（七场景实测参考）
运行完 `K=528` 后，终端打印的指标应与下表基本一致（不同 CUDA/驱动下 BF16 末位 ±0.03 属正常浮点差异）：

| 基准场景 | 原版 VGGT-1B（ATE / Rot / AUC@30 / CD） | LinearVGGT `K=528`（ATE / Rot / AUC@30 / CD） |
| :--- | :---: | :---: |
| `heads_s6_n32` | 1.45 cm / 2.37° / 89.42% / 2.56 cm | 1.44 cm / 2.23° / 89.30% / 2.82 cm |
| `desk_s2_n32` | 2.39 cm / 1.94° / 88.07% / 6.45 cm | 2.39 cm / 1.89° / 88.05% / 6.14 cm |
| `office_s16_n32` | 2.81 cm / 0.84° / 95.34% / 17.57 cm | 2.90 cm / 0.88° / 95.10% / 13.83 cm |
| `office_s5_n100` | 2.80 cm / 0.72° / 95.62% / 12.73 cm | 2.95 cm / 0.82° / 95.04% / 13.03 cm |
| `office_s2_n200` | 3.68 cm / 0.78° / 94.43% / 10.98 cm | 4.19 cm / 0.81° / 93.88% / 10.40 cm |
| `fail1_notex_s4_n32` | 11.31 cm / 10.85° / 74.03% / 10.67 cm | **10.06 cm / 10.28° / 74.95% / 9.40 cm** |
| `fail2_walk_s5_n32` | 1.37 cm / 0.63° / 90.37% / 13.76 cm | 1.37 cm / 0.62° / 90.40% / 16.58 cm |
| **七场景均值** | **3.69 cm / 2.59° / 89.61% / 10.67 cm** | **3.61 cm / 2.50° / 89.53% / 10.31 cm** |

---

## 5. 完整从零训练复现（可选，单卡 A800 约 1.8 小时）

> 如果你希望从零复现整套“频谱诊断 → 阶段一双支路独立对齐 → 阶段二解耦温和蒸馏”，请按以下 5 个子步骤依次执行。全程**零真值标签、零评测集泄露**。

### 5.1 Stage 0：24 层全局注意力频谱解剖（Fig. 1，约 1 分钟）
```bash
python3 scripts/analyze_global_attn_rank.py \
  --ckpt checkpoints/VGGT-1B/model.pt \
  --out-dir outputs/rank_analysis_repro \
  --num-views 8
```
输出 `outputs/rank_analysis_repro/rank_analysis.json`，包含全部 24 层 × 16 头的 SVD eRank、香农熵与 Frame-0 质量。

### 5.2 准备严格场景隔离的无标注蒸馏语料（约 7.4 GB 下载 → 压缩后 214 MB）
```bash
mkdir -p data/distill_raw

# 下载与全部 5 个评测场景 100% 不重合的 8 个公开 RGB 序列
wget -c -P data/distill_raw https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_room.tgz
wget -c -P data/distill_raw https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_360.tgz
wget -c -P data/distill_raw https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_teddy.tgz
wget -c -P data/distill_raw https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_plant.tgz
wget -c -P data/distill_raw https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_cabinet.tgz
wget -c -P data/distill_raw https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_teddy.tgz
wget -c -P data/distill_raw https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_desk.tgz
wget -c -P data/distill_raw http://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/stairs.zip

# 自动提取纯 RGB 帧（0 位姿/0 深度），并用内置 FORBIDDEN_EVAL_TOKENS 强制校验零泄露
python3 scripts/prepare_distill_data.py
```
完成后会生成 `data/distill_compact/manifest.json`（4,080 训练帧 + 641 验证帧）。

### 5.3 Stage 1A：16 层多长度 Bi-Delta 注意力迁移（约 12 分钟）
```bash
python3 scripts/train_stage1_mesanet_multilen.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --data-root data/distill_compact \
  --feat-dim 256 --rope-mode full \
  --view-choices 12,20,28,36 --steps 350 --lr 4e-3 \
  --out-ckpt outputs/repro_train/stage1_mesa256_multilen.pt
```
预期验证集 16 层平均 Rel-MSE 收敛至 **~0.0309**（Cosine 相似度 **~0.985**）。

### 5.4 Stage 1B：8 层 16 头 Box-MSA2/DSA 稀疏路由 KL 蒸馏（约 3.5 分钟）
```bash
python3 scripts/train_stage1_msa2_kl.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --data-root data/distill_compact \
  --num-groups 16 --idx-heads-per-group 2 --d-idx 32 --use-box-envelope 1 \
  --view-choices 12,20,28 --steps 200 --lr 3e-3 \
  --output-dir outputs/repro_train/stage1_msa2_kl_g16
```
预期验证集 KL 散度由 `0.849` 降至 **~0.311**，最佳权重保存于 `outputs/repro_train/stage1_msa2_kl_g16/msa2_indexer_best.pt`。

### 5.5 Stage 2：解耦温和端到端混合蒸馏（约 94 分钟）
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 scripts/train_stage2_spectral_hybrid.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --mesa-stage1-ckpt outputs/repro_train/stage1_mesa256_multilen.pt \
  --msa2-indexer-ckpt outputs/repro_train/stage1_msa2_kl_g16/msa2_indexer_best.pt \
  --data-root data/distill_compact \
  --feat-dim 256 --feature-map silu_sym --rope-mode full \
  --use-ridge-solve 1 --use-rms-norm 0 --use-beta-gate 1 \
  --msa2-groups 16 --msa2-idx-heads 2 --msa2-d-idx 32 --use-box-envelope 1 \
  --sparse-density 0.25 --k-max 528 --enable-sparse-in-train \
  --lora-rank 8 --lora-alpha 16.0 \
  --view-choices 12,20,28,36 --grad-checkpoint \
  --steps 225 --grad-accum 2 --lr 4e-5 --mesa-lr-mult 1.5 --val-every 75 \
  --output-dir outputs/repro_train/stage2_flagship
```
训练完成后，最佳检查点位于 `outputs/repro_train/stage2_flagship/stage2_spectral_best.pt`（验证损失由 `0.2672` 降至 `~0.2522`），可直接传入第 3、4 步的 `--hybrid-ckpt` 参数评测！

---

## 6. 重新生成论文矢量图与答辩 PPT（可选，纯 CPU）

```bash
# 重新绘制报告全部 7 张架构/频谱/蒸馏矢量图 (图 3–6, 8–10)
python3 scripts/generate_editorial_diagrams.py

# 重新绘制报告全部定量实验图 (图 1, 7, 11, 13, 14) 与 Part A / 失败案例可视化 (图 2, 12)
python3 scripts/plot_paper_figures.py
python3 scripts/plot_part_a_pcd.py
python3 scripts/plot_failure_cases.py

# 重新编译 19 页中文报告 (XeLaTeX)
cd report/tex_zh && xelatex -interaction=nonstopmode main.tex && xelatex -interaction=nonstopmode main.tex && cp main.pdf ../LinearVGGT_Report_ZH.pdf && cd ../..

# 重新生成 24 页答辩 PPT (HTML + 16:9 矢量 PDF，需本机有 chromium)
python3 scripts/build_defense_slides.py
```

---

## 7. 常见报错与排查（FAQ）

1. **`ModuleNotFoundError: No module named 'vggt'`**
   - 原因：未执行第 1.4 步克隆 `third_party/vggt`，或未在项目根目录下运行脚本。
   - 解决：确认当前目录为项目根目录且存在 `third_party/vggt/vggt/models/vggt.py`。

2. **下载 `facebook/VGGT-1B` 卡住或连接超时**
   - 解决：先执行 `export HF_ENDPOINT=https://hf-mirror.com` 再重新运行第 2 步下载命令。

3. **跑 `bench_scaling_n1000.py` 时提示 `CUDA out of memory`**
   - 解决：必须带上环境变量 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，并根据显存大小把 `--ns-ours` 和 `--ns-vggt` 调低（24 GB 显卡上限 `200`，40 GB 显卡上限 `400`，80 GB 显卡可完整跑通 `1000`）。

4. **旧显卡（如 V100 / T4，不支持 BF16 或 Triton Ampere `cp.async`）报错**
   - 原因：本项目 5 个融合 Triton 核面向 Ampere（SM80+，如 RTX 30/40、A100、A800、H20、H100）的 BF16 Tensor Core 设计。
   - 解决：请使用 SM80+ 架构 GPU（如学校计算节点或 AutoDL A800/4090）复现。
