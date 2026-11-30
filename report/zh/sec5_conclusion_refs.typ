// 第五章：局限性、总结展望、参考文献与个人贡献声明

= 局限性、总结与展望

== 局限性与边界条件分析

尽管本文提出的频谱引导混合线性化框架在常规、动态及长序列场景中取得了显著的精度-效率平衡，系统评测仍诚实暴露出两项值得深入探讨的边界条件：
1. *极度弱纹理场景下的精度退化*：在极端白墙弱纹理场景 `fr3_structure_notexture_near` ($N=32$) 中，旗舰版 `PolaFormer + Spectral-8` 虽保持 100% 注册率与 1.90 s 低延迟，但其 ATE RMSE 由全量教师的 1.72 cm 上升至 *9.23 cm*（旋转误差由 5.22° 升至 8.19°，AUC\@30 由 84.86% 降至 75.24%，Chamfer 距离由 5.77 cm 升至 9.26 cm）。机理上，当图像缺乏显著高频角点时，浅层与深层全局注意力需要借助更细腻的长程低对比度梯度传递微弱几何线索；线性核（即便经过极性幂次增强）的有限秩全局状态累加仍会在纯色大平面上引入额外的平滑化误差。
2. *长序列显存开销与底层算子融合空间*：在 `long_office` ($N=200$) 上，旗舰版的峰值显存为 *27.82 GB*（原版 VGGT-1B 借助 FlashAttention 为 19.69 GB）。其原因在于 PolaFormer 将特征维度扩增为 $2d$（正负极性双通道）且为保障长序列数值稳定在 PyTorch 层面显式物化了 FP32 特征张量，尚未编写融合分块（Chunkwise Fused）Triton/CUDA 核函数。这意味着当前 2.25× 的墙钟加速与显存表现仍有可观的底层系统优化潜力。

== 总结与未来展望

本文针对多视角三维视觉基础模型 VGGT-1B 开展了从系统基准评测到频谱引导次二次加速的完整研究。在 Part A 中，我们通过 7 组多维度基准对比量化了前馈模型相对于经典 COLMAP 在弱纹理、大基线与动态场景中的鲁棒性优势，并在 H20 上实测拟合出二次延迟律 $T(N) = 40.70 N + 1.212 N^2$ ms，定位全局注意力为长序列的核心算力瓶颈（$N=256$ 时占 90.54%）。在 Part E 中，我们首次揭示了 VGGT-1B 24 层全局注意力的“中层高秩几何瓶颈（L10–L16）+ 深层首帧锚定（L19）+ 浅/末层极低秩”频谱律，并据此构建了严格满足 R2 场景隔离的两阶段无标注混合线性化框架 *LinearVGGT*。零样本实验证明，旗舰模型在 $N=200$ 长序列实现 2.25× 加速的同时保持 93.20% AUC\@30，且在 `heads` 与 `walking_xyz` 上反超全量教师；对照消融以 +75.93 pp 的巨大优势印证了频谱选层的核心价值。

未来工作可沿三个方向进一步推进：（1）基于 FlashLinearAttention / Triton 编写融合的 FP32 状态累加极性线性注意力内核，消除显存膨胀并进一步将 $N=200$ 加速比推向 3.5× 以上；（2）在蒸馏语料中引入更多弱纹理室内白墙片段并结合边缘感知特征损失，弥补无纹理场景的精度落差；（3）将本文频谱混合线性化与 token 剪枝（如 AVGGT）正交结合，探索 500–1000 视角级超长序列的实时端到端重建。

== 参考文献

#set text(size: 8.8pt)
#set par(leading: 0.62em, spacing: 0.48em, hanging-indent: 1.8em)

[1] J. L. Schönberger and J.-M. Frahm, "Structure-from-Motion Revisited," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 4104–4113.

[2] S. Wang, V. Leroy, Y. Cabon, B. Chidlovskii, and J. Revaud, "DUSt3R: Geometric 3D Vision Made Easy," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024, pp. 20697–20709.

[3] V. Leroy, Y. Cabon, and J. Revaud, "Grounding Image Matching in 3D with MASt3R," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2024.

[4] J. Wang, M. Chen, N. Karaev, A. Vedaldi, C. Rupprecht, and D. Novotny, "VGGT: Visual Geometry Grounded Transformer," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2025.

[5] R. Murai, E. Dexheimer, and A. J. Davison, "MASt3R-SLAM: Real-Time Dense SLAM with 3D Reconstruction Priors," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2025.

[6] D. Maggio, H. Lim, and L. Carlone, "VGGT-SLAM: Dense RGB SLAM Optimized on the SL(4) Manifold," *arXiv preprint arXiv:2505.12549*, 2025.

[7] Z. Teed and J. Deng, "DROID-SLAM: Deep Visual SLAM for Monocular, Stereo, and RGB-D Cameras," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2021.

[8] A. Katharopoulos, A. Vyas, N. Pappas, and F. Fleuret, "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2020, pp. 5156–5165.

[9] W. Meng, Y. Luo, X. Li, D. Jiang, and Z. Zhang, "PolaFormer: Polarity-Aware Linear Attention for Vision Transformers," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2025.

[10] M. Zhang, K. Bhatia, H. Kumbong, and C. Ré, "The Hedgehog & the Porcupine: Expressive Linear Attentions with Softmax Mimicry," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.

[11] M. Zhang, S. Arora, R. Chalamala, A. Wu, B. Spector, A. Singhal, K. Ramesh, and C. Ré, "LoLCATs: On Low-Rank Linearizing of Large Language Models," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2025.

[12] E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2022.

[13] AVGGT Authors, "AVGGT: Accelerating Visual Geometry Grounded Transformer via Adaptive Token Reduction," *arXiv preprint*, 2025.

[14] VGG-T3 Authors, "VGG-T3: Offline Feed-Forward 3D Reconstruction at Scale with Test-Time Training," *arXiv preprint*, 2025.

[15] Zebra3D & LinearVGGT Authors, "Sub-Quadratic Multi-View 3D Foundation Models via Sparse/Linear Cross-View Attention," *arXiv preprint*, 2026.

[16] J. Sturm, N. Engelhard, F. Endres, W. Burgard, and D. Cremers, "A Benchmark for the Evaluation of RGB-D SLAM Systems," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2012; B. Glocker et al., "Real-Time RGB-D Camera Relocalization (7-Scenes)," in *ISMAR*, 2013.

#set text(size: 10pt)
#set par(leading: 0.72em, spacing: 0.85em, hanging-indent: 0em)

== 个人贡献与开源归属声明

本项目为南方科技大学 AI206（2026 秋季）Track 2 *个人独立项目*，从问题定义、实验管线搭建、频谱诊断分析、双向线性注意力核实现、多卡无标注自蒸馏训练到全部定量评测与中英文报告撰写均由本人独立完成。

*开源组件与预训练权重致谢*：本项目直接复用了 Meta FAIR 开源的 `facebookresearch/vggt` 模型定义与官方预训练 `VGGT-1B` 权重（存放于 `third_party/vggt/`，未修改其上游许可）、开源几何重建库 `pycolmap` 作为经典 SfM 基线，以及公开学术数据集 TUM RGB-D 与 Microsoft 7-Scenes。

*本项目全部原创代码文件清单*：
- 核心库（`src/`）：`src/datasets.py`（多数据集统一读取）、`src/metrics.py`（Sim(3) Umeyama 对齐、AUC 与 Chamfer 评测）、`src/linear_attn.py`（ELU+1 / PolaFormer-Pure / Hedgehog 双向线性核、FP32 累加与 LoRA 注入）、`src/distill_dataset.py`（R2 隔离无标注多视角采样器）。
- 实验与训练脚本（`scripts/`）：`scripts/run_vggt_smoke.py`（H20 算力分模块剖析）、`scripts/eval_colmap.py` & `scripts/eval_vggt.py` & `scripts/compare_part_a.py`（Part A 评测与对比可视化）、`scripts/analyze_global_attn_rank.py`（24 层 SVD/熵频谱诊断）、`scripts/prepare_distill_data.py`（R2 场景隔离预处理）、`scripts/train_stage1_transfer.py`（Stage 1 逐层注意力迁移）、`scripts/train_stage2_distill.py`（Stage 2 4×H20 DDP 端到端 LoRA 自蒸馏）、`scripts/pack_eval_subset.py`、`scripts/plot_profiling.py` 与 `scripts/plot_part_e_results.py`。
