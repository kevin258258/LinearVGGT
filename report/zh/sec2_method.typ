// 第二章：方法

= 方法

本章系统阐述本文的两大技术模块：第一部分（Part A）介绍基线模型与统一 Sim(3) 多视角评测体系；第二部分（Part E）详述面向 VGGT-1B 的 24 层频谱/熵诊断方法、三种双向线性注意力核心算子、两阶段无标注自蒸馏架构以及严格的 R2 场景隔离协议。

== Part A：基线管线与统一三维评测体系

=== 对比基线与推理设定

我们选取两类代表性范式作为 Part A 基准：
- *经典增量式 SfM（COLMAP）*：基于 `pycolmap` 构建完整管线，包含 SIFT 特征提取、穷举特征匹配与增量式建图（Incremental Mapping），在 CPU 上运行以反映传统几何方法的精度上限与鲁棒性边界。
- *前馈三维基础模型（VGGT-1B）*：采用官方预训练 `facebook/VGGT-1B` 权重，输入图像统一调整为 $392 times 518$（满足 DINOv2 14×14 patch 整除约束），在 NVIDIA H20 上以 `bfloat16` 精度执行单次前向推理。VGGT 聚合器由 24 层交替注意力块构成：每层先执行帧内自注意力（Frame Attention，复杂度 $O(N P^2)$），再执行跨全部视角 token 的全局自注意力（Global Attention，复杂度 $O(N^2 P^2)$），最终由相机头（Camera Head）与 DPT 深度/点云头解码出位姿与稠密几何。

=== Sim(3) 对齐与定量评测指标

由于单目多视角重建存在全局尺度与坐标系自由度，所有预测相机中心 ${ hat(bold(c))_i }_(i=1)^M$ 与真值相机中心 ${ bold(c)_i }_(i=1)^M$ 均通过 Umeyama 算法求解最优相似变换 $(s, bold(R), bold(t)) in "Sim"(3)$ 进行对齐：
$ (s^*, bold(R)^*, bold(t)^*) = arg min_(s, bold(R), bold(t)) sum_(i=1)^M norm(s bold(R) hat(bold(c))_i + bold(t) - bold(c)_i)_2^2 $
在此基础上，从四个维度量化系统性能：
1. *位姿绝对与相对精度*：绝对轨迹误差均方根 ATE RMSE（cm，↓）、平均绝对旋转误差 Rot Mean（deg，↓），以及面向全部相机对的相对旋转准确率 RRA\@15、相对平移方向准确率 RTA\@15 与综合曲线下面积 AUC\@5 / AUC\@15 / AUC\@30（%，↑）。
2. *注册完整性*：成功注册的视角比例 Reg. Rate（%，↑），用于暴露经典 SfM 在退化场景下的丢帧问题。
3. *三维几何重建质量*：利用 Sim(3) 变换将预测点云（VGGT 取置信度前 50% 像素，COLMAP 取稀疏三角化点云）映射至真值深度反投影点云坐标系，计算单向精度（Accuracy）、完整度（Completeness）及二者均值 Chamfer 距离（cm，↓）。
4. *算力与显存开销*：端到端推理耗时（s，↓）及 GPU 峰值显存占用（GB，↓）。

== Part E：频谱引导的混合线性化 VGGT（LinearVGGT）

=== 24 层全局注意力频谱与熵诊断

线性注意力本质上是通过特征维度 $d'$-秩核矩阵近似原始 $L times L$ Softmax 注意力矩阵 $A = "softmax"(Q K^top / sqrt(d))$。因此，某层能否在不损伤几何精度的前提下被线性化，根本上取决于其真实注意力矩阵的*有效秩*与*分布集中度*。为此，我们对 VGGT-1B 全部 24 层全局注意力模块（每层 16 个注意力头）的采样注意力子矩阵 $A^((l,h)) in RR^(1024 times L)$ 进行奇异值分解 $A^((l,h)) = U Sigma V^top$，定义四项互补诊断指标：
- *有效秩（Effective Rank, eRank）*：令归一化奇异值分布 $p_k = sigma_k / sum_j sigma_j$，则 $"eRank" = exp(-sum_k p_k ln p_k)$，衡量矩阵实际占据的独立子空间维度。
- *90% 能量截断秩（$r_(90)$）*：累计奇异值能量 $sum_(k=1)^r sigma_k^2 / sum_j sigma_j^2 >= 0.90$ 所需的最小秩。
- *归一化香农熵（Normalized Entropy）*：逐行计算 $H_i = -sum_j A_(i j) ln A_(i j) / ln L in [0, 1]$，值越低表示注意力越尖锐（集中于少数几何对应点）。
- *首帧锚定质量（Frame-0 Mass）*：所有非首帧 token 分配给参考帧（第 0 帧）的注意力权重之和，用于识别承担全局坐标系锚定功能的枢纽层。

依据上述频谱画像（详见第四章），我们将高秩低熵几何瓶颈层保留为精确 Softmax 注意力，而将大量低秩高熵冗余层替换为线性注意力，形成 *Spectral-$K$ 混合架构*（本文重点研究 $K=5$ 即 `[L11–L15]` 与旗舰版 $K=8$ 即 `[L10–L16, L19]`）。

=== 三种双向线性注意力核心与 FP32 状态累加

与自回归语言模型不同，多视角三维重建中的全局注意力具有完全*双向（非因果）*特性，所有帧的 token 彼此可见。给定经 RoPE 位置编码与 QK-Norm 处理后的查询、键、值张量 $Q, K, V in RR^(L times d)$，双向线性注意力通过先计算全局键值状态矩阵 $S = phi(K)^top V in RR^(d' times d)$ 与归一化向量 $z = sum_(j=1)^L phi(K_j) in RR^(d')$，将复杂度降至 $O(L d' d)$：
$ "LinAttn"(Q, K, V)_i = (phi(Q_i)^top (sum_(j=1)^L phi(K_j) V_j^top)) / (phi(Q_i)^top (sum_(j=1)^L phi(K_j)) + epsilon) $
在长序列（$N=200$ 时 $L > 2 times 10^5$）下，直接在 `bfloat16` 中累加数以十万计的非负键向量极易引发指数溢出或分母精度塌缩。为此，我们在 `src/linear_attn.py` 中强制采用 *FP32 键值状态累加（`_fp32_linear_attention`）*，在保持外围投影与残差流为 BF16 的同时彻底消除数值发散。在此统一框架下，本文实现并系统对比了三种双向核映射算子：
1. *ELU+1（基准核）*：$phi(x) = "ELU"(x) + 1$，可选配逐通道仿射校准参数（`use_affine_calib`），映射维度 $d' = d = 64$，计算开销最低。
2. *PolaFormer-Pure（极性幂次核）*：受 PolaFormer [9] 启发，将特征显式拆分为正负极性通道 $psi(x) = ["ReLU"(x)^p, "ReLU"(-x)^p] in RR^(2d)$，其中每头可学习有界幂指数 $p in [1, 5]$ 通过 Sigmoid 映射受控调节，既保留符号相关性又以高次幂恢复 Softmax 的尖锐聚焦能力，同时避免引入破坏跨视角等变性的空间局部卷积（故称 Pure）。
3. *Hedgehog（可学习特征映射核）*：受 Hedgehog [10] 启发，通过每头可学习线性投影 $W_h in RR^(d times m)$ 与对称指数映射 $phi(x) = ["softmax"(W_h x), "softmax"(-W_h x)]$ 显式逼近 Softmax 核的尖峰分布特性。

=== 两阶段无标注自蒸馏与严格 R2 场景隔离

为避免依赖昂贵的三维真值标注并杜绝测试集数据泄露，我们设计了完全无标注的两阶段自蒸馏框架（4× H20 DDP 并行训练）：

*Stage 1（逐层注意力输出迁移，Attention Transfer）*：冻结全部 VGGT-1B 教师权重，在单次无梯度教师前向中通过前向钩子（Forward Hook）捕获每个待替换层的真实输入 $(Q, K, V)$ 与 Softmax 输出 $O_"tea"^((l))$，仅优化各线性注意力核的轻量参数（ELU 校准仅 38.9K 参数，PolaFormer-Pure 仅 97.6K 参数），最小化混合相对均方误差与余弦距离损失，实现快速、独立的算子选优与良好初始化。

*Stage 2（端到端 LoRA 多任务几何自蒸馏）*：加载 Stage 1 权重并按频谱策略组装混合学生模型，冻结全部原始 VGGT 权重，仅在全局注意力块的 `qkv` 与 `proj` 线性层注入低秩适配矩阵 LoRA（秩 $r in {16, 24}$，$alpha = 2r$），与线性核参数联合端到端训练。学生模型直接向冻结的 VGGT-1B 教师对齐四项无标注几何输出：
$ cal(L)_"distill" = w_"pose" cal(L)_"SL1"(hat(bold(p))_s, hat(bold(p))_t) + w_"depth" cal(L)_1(ln(hat(D)_s + epsilon), ln(hat(D)_t + epsilon)) + w_"pts" cal(L)_"SL1"(hat(bold(X))_s, hat(bold(X))_t) + w_"feat" cal(L)_"SL1"(bold(F)_s, bold(F)_t) $
其中 $hat(bold(p)), hat(D), hat(bold(X)), bold(F)$ 分别代表教师与学生预测的相机位姿编码、深度图、世界坐标点云与聚合器末层特征。

*严格 R2 场景隔离协议*：为确保零样本评测的绝对公信力，我们在数据预处理脚本（`scripts/prepare_distill_data.py`）中硬编码了评测场景黑名单（禁止包含 `freiburg1_desk`、`long_office`、`walking_xyz`、`notexture`、`heads` 任何片段），仅提取纯 RGB 图像构建紧凑蒸馏语料库：包含 *14 个训练场景（4,080 帧）*（TUM `fr1_360` / `fr1_plant` / `fr1_room` / `fr1_teddy` / `fr2_desk` / `fr3_teddy`、7-Scenes `stairs/seq-01..05` 及 VGGT 示例 `kitchen` / `llff_fern` / `llff_flower`）与 *3 个验证场景（641 帧）*（`fr3_cabinet`、`stairs/seq-06`、`room`）。整个蒸馏流程不使用任何相机位姿或深度真值，且与 Part A/E 全部 5 个评测场景 100% 物理隔离。
