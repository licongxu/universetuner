# Single-Chip (32 GB v6e-1) Long-Sequence OPSD + Flex Start 自动训练方案

## 1. 核心架构与显存优化（16K–20K 序列稳跑 32 GB HBM）

[`scripts/opsd_v6e1.py`](../scripts/opsd_v6e1.py) 在单卡 `v6e-1`（31.24 GB 可用 HBM）上实现了单份冻结 BF16 Base 权重（~8.05 GB）复用的三阶段 OPSD：

1. **Student Rollout（LoRA ON, vLLM-TPU）**：
   - 使用 `rollout_hbm=0.88`（含常驻基地权重），为 `max_model_len=17920` 留出约 `11.09 GB` KV cache（支持 8–9 并发）。
   - 生成结束后通过 `release_vllm_for_training()` 显式释放 KV cache 及 unrolled decoder 权重（绕过 Tunix `delete_state_buffers` 因 scanned/unrolled 层名不一致导致的 7.2 GB 权重泄漏），HBM 立即回落至 `~8.3 GB`。
2. **Student-Support Top-K Reverse KL（防特权上下文泄露）**：
   - 默认 `--objective student_topk_rkl` + `--teacher-prompt anti_leak` + `--teacher-mode fixed` + `--distill-filter wrong_only` + `--learning-rate 2e-5`。
   - **治本机制**：先用闭卷 Student 前向提取自身 `top_k=64` 候选 token 集合，再让 Teacher（在 `<internal_notes>` + 严禁提及参考答案的 `anti_leak` prompt 下）仅在这 64 个闭卷候选上计算条件分布 $\tilde{p}_T$，并最小化重归一化 Reverse KL $D_{\mathrm{KL}}(\tilde{p}_S \| \tilde{p}_T)$。由于任何闭卷支持集之外的特权元话语（如 `"reference solution"`）梯度恒为 0，从数学上彻底杜绝特权上下文泄露与尾部分布熵爆炸；同时通过 `wrong_only` 门控仅蒸馏答错轨迹，保护已答对样本不被退化。
   - 亦保留 `ema` / `dynamic` teacher 与 `topk_jsd` / `topk_fkl` / `sampled` 目标用于对照消融。
   - 使用 `attention=autoselected`（TPU Splash Attention）+ 仅对 completion 段做分块 `apply_output_head(tile=256)`，避免 20K 序列全词表 logits OOM。
3. **Student Training（LoRA ON, AdamW）**：
   - 复用 `paper_grpo.py` 函数式 LoRA（`r=16, alpha=32`, 29.49M 参数）与 `sft.py` 32 GB remat 补丁（GDN chunk scan checkpoint + Qwen3.5 子层 `@nnx.remat`）。
   - 按序列桶宽（`bucket_width`）`micro_batch=1` + 梯度累积更新 AdamW，峰值常驻 HBM 仅 `~9 GB`。
   - 实时监控并向 TensorBoard / GCS 上报 `leakage_rate`（闭卷输出提及参考答案的比例）。
4. **安全回同步**：
   - `sync_vllm_after_training()` 先写入 merged LoRA 权重到 vLLM，立刻释放临时 merged 权重，再重建 KV cache，避免 32 GB 峰值撞顶。

---

## 2. Flex Start 自动训练脚本

位于 [`finetune/create_qft_opsd_v6e1.sh`](../finetune/create_qft_opsd_v6e1.sh) 与 [`finetune/startup-qft-opsd-v6e1.sh`](../finetune/startup-qft-opsd-v6e1.sh)：

### 提交 12 小时 Flex Start 任务（推荐 EU `europe-west4-a` 或 US `us-east5-a` / `us-east5-b`）
```bash
./finetune/create_qft_opsd_v6e1.sh \
  --zone europe-west4-a \
  --name opsd-easy-v6e1-rkl-v2-001 \
  --steps 128 \
  --hours 12 \
  --save-every 10 \
  --eval-every 20
```

### 断点续训
```bash
./finetune/create_qft_opsd_v6e1.sh \
  --zone europe-west4-a \
  --name opsd-easy-v6e1-rkl-v2-002 \
  --steps 128 \
  --hours 10 \
  --save-every 10 \
  --eval-every 20 \
  --resume-from gs://tpu_2026_local_llm/finetune_detail/qft/opsd-easy-v6e1-rkl-v2-001
```

### 改用 Spot（如果 Flex Start 排队较久）
```bash
./finetune/create_qft_opsd_v6e1.sh --spot --zone europe-west4-a --name opsd-easy-v6e1-spot-001
```

---

## 3. GCS 归档与 TensorBoard 实时查看

所有产物自动同步至 `gs://tpu_2026_local_llm/finetune_detail/qft/<RUN_NAME>/`：
- `checkpoints/<step>/`：Orbax 完整断点（`adapters`, `ema_adapters`, `optimizer`, `step`, `best_val`）
- `rollouts/train-*.jsonl.gz` 与 `val-*.jsonl.gz`：每条推理全文、长度、QFT verifier reward、loss、KL
- `metrics.csv` / `metrics.jsonl` / `tensorboard/`、`validation-*.json`、`best.json`、`progress.json`、`speed_benchmark.json`

通过 IAP 隧道在本地浏览器看 TensorBoard（`http://localhost:6006`）：
```bash
gcloud alpha compute tpus tpu-vm ssh <NODE_ID> --zone=<ZONE> --tunnel-through-iap -- -L 6006:127.0.0.1:6006
# 在 TPU 上执行：
# /opt/envs/tpu_rl/bin/tensorboard --logdir /mnt/data/local_llm_model/Qwen3.5-4B-Base_checkpoints/opsd_runs --host 127.0.0.1 --port 6006
```
