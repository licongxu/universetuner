## Agentic paper dataset

Use the `tpu_rl` virtual environment for this work, including data preparation, training, and inference. Activate it before any command:

```
source ~/envs/tpu_rl/bin/activate
```

Inference on this TPU uses the latest `vllm-tpu` release and the matching `tpu-inference`. That is the TPU build. Do not install the CUDA `vllm` package, and do not stay on `vllm-tpu` 0.25.0.


Bucket: `gs://lxu-hpc-backup-20261102/rds/agentic_paper_dataset/`

The VM service account `35288729665-compute@developer.gserviceaccount.com` has `roles/storage.objectViewer`. Read the bucket in place. Copy files onto the machine only when the user asks. Leave the PDFs in GCS.

The backup is a partial fetch of a planned corpus: pre-2022 refereed articles with an arXiv PDF, ranked by ADS citation count, 40 primary classes × 250. What is actually there is 892 PDFs and 10,000 human paragraphs from 561 of those PDFs.

Training target: Ornith-1.5-9B should write one paragraph that sounds like these papers when the scientific content and the previous paragraph are fixed. This does not teach full-paper structure or new results.

Hardware is one TPU v6e chip (32GB HBM). Ornith-1.5-9B is about 18GB in bf16.

Checkpoints for this run go to `/mnt/data/local_llm_model/paper_writier_checkpoints`. `~/local_llm_model` is a symlink to `/mnt/data/local_llm_model`. Do not write them into the Gemma checkpoint tree.

### Files

| File | What it is |
|---|---|
| `SOURCE.txt` | Collection plan described above |
| `pdfs/` | 892 PDFs, about 2.1GB, grouped by arXiv class. Not a training input |
| `metadata.jsonl` | 892 rows: bibcode, subfield, title, authors, year, citation_count, journal, bibstem, doi, arxiv_id, abstract, pdf, bytes |
| `failures.jsonl` | 308 download failures, 303 of them HTTP 406 |
| `y_human.jsonl` | 10,000 human paragraphs from 561 PDFs, with section, citations, and previous/following context. 54MB |
| `y_human_synthetic.qwen38.jsonl` | 10,000 paired rows, one per human paragraph. This is the training file. 119MB |
| `y_human_synthetic.jsonl` | 62-row DeepSeek pilot |
| `y_human_synthetic.pilot-v1.jsonl` | 1 row |
| `y_human_synthetic.pilot-v2.jsonl` | 2 rows |
| `*.log`, `*.pid` | Generation logs, not examples |

### Training row

`y_human_synthetic.qwen38.jsonl` carries the human fields (`pdf`, `subfield`, `section`, `paragraph`, `n_words`, `citations_used`, `prev_context`, `after_context`) plus `input_prompt`, `ai_slop_paragraph`, `thinking_chain`, `structured_notes`, `input_style`, `synthetic_id`, and `generation`.

Every row was synthesized by `qwen3.8-flash-next-unsloth-ud-q4_k_xl`, `generation.version` 3, `semantic_reviewed` false. Every `thinking_chain` starts with `<think>`.

`input_style` counts: rewrite 1735, contextual 1699, structured_notes 1676, rewrite_with_context 1634, compact_brief 1633, editor_brief 1623.

Paragraph length: median 135 words, 90th percentile 211, max 374. Largest sections: introduction 2594, methods 1024, abstract 414, conclusion 357, results 296. The rows cover 39 subfields. `citations_used` is empty on 4755 rows. `prev_context` is `None` on 414 abstracts.

`structured_notes` is present on every row and has `task_instruction`, `purpose`, `core_claims`, `facts_and_numbers`, `conditions_and_limitations`, `equations`, `citations`, `previous_context_link`, and `source_issues`.
