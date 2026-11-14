# Plan: human-sounding scientific paragraphs on Ornith-1.5-9B

Dataset facts live in `AGENTS.md`. This file is the training plan.

## Outcome

Ornith-1.5-9B writes one paragraph in the voice of the source papers when two things are fixed: the scientific content (`structured_notes`) and the previous paragraph (`prev_context`). The supervised target is the human `paragraph`.

The run does not try to produce a full paper, invent results, or match the source paragraph word for word.

## Constraints

- Data stays at `gs://lxu-hpc-backup-20261102/rds/agentic_paper_dataset/`. Read it there. Copy only if the user asks. Do not download `pdfs/`.
- Training file: `y_human_synthetic.qwen38.jsonl` (10,000 rows, 561 papers).
- One TPU v6e, 32GB HBM. Ornith-1.5-9B bf16 weights are about 18GB. Use LoRA on attention and FFN, rank 16 or 32. Full-parameter fine-tuning does not fit, and the Gemma 4 E2B full-FT recipe does not apply.
- The current finetune configs target Gemma 4 E2B. First confirm the trainer can load Ornith-1.5-9B (Qwen3.5-family) and run LoRA SFT. Do not start data generation until that load succeeds.

## Steps

1. **Load the base model.** Place Ornith-1.5-9B where the trainer can read it. Run a one-step LoRA forward/backward on a dummy batch at sequence length 2048. Stop if it does not fit in 32GB HBM, and lower the sequence length before changing the task.
2. **Build SFT rows from the bucket.** Input is `structured_notes` (task, purpose, claims, numbers, limits, citations) plus `prev_context`. Target is `paragraph` only. Keep all six `input_style` values, with `contextual`, `rewrite_with_context`, and `editor_brief` preferred. Leave `ai_slop_paragraph` and `thinking_chain` out of the target.
3. **Split by PDF.** Hold out about 10% of the 561 papers. Every paragraph from a paper stays on one side. Write the paper ids into the run directory.
4. **LoRA SFT.** Rank 16 first. One epoch, then a second only if held-out loss is still falling and samples are not copies of the source paragraph. Sequence length 2048. Batch size 1 if that is what fits.
5. **Read held-out samples before any preference training.** For each held-out paper, generate from the notes and the previous paragraph. Keep the checkpoint only if claims, numbers, and citations are still present and a blind read beats base Ornith.
6. **Short DPO, only after step 5 passes.** Same input as SFT. Chosen is `paragraph`. Rejected is `ai_slop_paragraph`. Small learning rate, few steps. The rejection was written by another model as a caricature, so a long DPO run will teach the model to avoid stock phrases instead of writing like these papers.
7. **Stop.** Do not start GRPO. These files have no reward for sounding human, and overlap with the source paragraph rewards memorization.

## Evaluation

On the held-out papers, compare base Ornith and the LoRA checkpoint on the same notes and previous paragraph.

- Content: claims, numbers, and citations from `structured_notes` still appear, and no new quantitative claim shows up.
- Voice: a blind read prefers the checkpoint on more held-out paragraphs than the base model.
- Regression: a handful of unrelated Ornith prompts (reasoning and code) still get coherent answers.

ROUGE against the source paragraph is not the success metric. A high score means the model memorized the paragraph.

## Out of scope

- Copying the corpus onto the home disk or `/mnt/data`.
- Training on PDFs, `metadata.jsonl`, pilot files, logs, `ai_slop_paragraph`, or `thinking_chain`.
- Full-parameter fine-tuning, GRPO, and training a reward model.
- Paper-level outlining, citation generation, or producing results that are not in the notes.
