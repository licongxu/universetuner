# Generation length for multiple-choice benchmarks

Checked 2026-09-29. This note records what published eval code and papers actually say about how long a model may generate. It does not invent a GPQA protocol.

## What is not published

The Gemma 4 technical report states that Table 5, which includes GPQA Diamond 43.4 for E2B, was run with models in thinking mode unless a column says otherwise. The evaluation section does not give the GPQA prompt, the number of samples per question, the sampling parameters, or a maximum generation length.

Source: Gemma Team, [Gemma 4 Technical Report](https://arxiv.org/html/2607.02770), Table 5 caption: "All models are in thinking mode unless explicitly stated."

The Gemma 4 model card repeats the 43.4 figure and documents sampling of temperature 1.0, top_p 0.95, top_k 64 as the recommendation for use. It does not say that those values, or any token cap, are the GPQA harness.

Source: [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4).

The thinking guide's `max_new_tokens=1024` is a code sample for parsing a thought channel. It is not described as a benchmark setting.

Source: [Thinking mode in Gemma](https://ai.google.dev/gemma/docs/capabilities/thinking).

The original GPQA paper evaluates zero-shot, few-shot, zero-shot chain-of-thought, and few-shot chain-of-thought. It prints the prompts in the appendix and extracts answers with a regex. It does not publish a maximum generation length.

Source: Rein et al., [GPQA: A Graduate-Level Google-Proof Q&A Benchmark](https://arxiv.org/abs/2311.12022), arXiv:2311.12022.

So 1024, 2048, 4096, 8192, and 12288 are harness choices used by some groups. None of those numbers is Google's published GPQA budget.

## What published harnesses actually do

| Source | Length policy | Scoring if the answer string is missing | Other facts that change the number |
| --- | --- | --- | --- |
| EleutherAI `lm-evaluation-harness`, task `gpqa_*_cot_zeroshot` | The task yaml does not set `max_gen_toks`. The library fallback is 256. | Two metrics: `strict-match` looks for `The answer is ...`; `flexible-extract` takes the last `(A)`–`(D)`. | Greedy decoding: `temperature: 0.0`, `do_sample: false`. Prompt ends with `Let's think step by step:`. |
| EleutherAI issue #2081 and PR #3131 | Users report GPQA chain-of-thought stopping at 256 tokens. The PR raises the n-shot CoT config to 1024 because the default "is not enough for Chain-of-Thought inference and hurt accuracy." A review comment suggests 2048 or 4096 for a thinking model (Qwen3-32B). | Same regex metrics as above. | These are patches to one harness, not a shared standard. |
| OpenAI `simple-evals` `GPQAEval` | The chat sampler default is `max_tokens=1024`. The runner sets `max_tokens=2048` for GPT-4o and GPT-4.1, and leaves GPT-4-0613 on the class default of 1024. | Regex for `ANSWER: LETTER`. No match scores 0. | Choices are shuffled with `random.Random(0)`. The runner repeats the set 10 times unless `--n-repeats` is set. Sampler default temperature is 0.5. |
| Epoch AI GPQA Diamond | Their own default is no maximum output length. For Grok 4 they set 128,000 tokens because xAI recommended it. | If the reply is not `ANSWER: LETTER`, the item scores 0. Network failures are counted separately and generally scored incorrect. | They use the simple-evals prompt. They say a format miss can put accuracy below the 25% chance line. |

Sources, in the same order:

- Task file on `main`: [lm_eval/tasks/gpqa/cot_zeroshot/_gpqa_cot_zeroshot_yaml](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/gpqa/cot_zeroshot/_gpqa_cot_zeroshot_yaml). `generation_kwargs` sets `temperature: 0.0` and does not set `max_gen_toks`.
- Library fallback: [docs/API_guide.md](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/API_guide.md), "`max_gen_toks` ... Default is 256 or set in task yaml." Maintainer confirmation that 256 is the fallback: [issue #2702](https://github.com/EleutherAI/lm-evaluation-harness/issues/2702).
- Truncation report: [issue #2081](https://github.com/EleutherAI/lm-evaluation-harness/issues/2081). Length change and the accuracy comment: [PR #3131](https://github.com/EleutherAI/lm-evaluation-harness/pull/3131).
- Sampler and GPQA loop: [sampler/chat_completion_sampler.py](https://github.com/openai/simple-evals/blob/main/sampler/chat_completion_sampler.py) (`max_tokens: int = 1024`) and [gpqa_eval.py](https://github.com/openai/simple-evals/blob/main/gpqa_eval.py). Runner overrides and `n_repeats or 10`: [simple_evals.py](https://github.com/openai/simple-evals/blob/main/simple_evals.py).
- Epoch methodology and the Grok 4 exception: [GPQA Diamond | Epoch AI](https://epoch.ai/benchmarks/gpqa-diamond). Quote: "we used a maximum output length per request of 128,000 tokens (default is no maximum), as recommended by xAI."

These setups are not the same experiment. A score from one of them is not a reproduction of another, and none of them is documented as the Gemma 4 Table 5 setup.

## The length signal the APIs already return

OpenAI's chat completion reference defines `finish_reason`:

- `stop`: the model hit a natural stop, or a stop sequence that was requested.
- `length`: generation hit the requested maximum or the token limit. The text is an incomplete output. The HTTP status is still success.

Source: [Create chat completion](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/), field `finish_reason`. Azure documents the same split: `length` means incomplete output because of `max_completion_tokens` or the token limit ([Work with chat completion models](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/chatgpt)).

A short reply and a cut-off reply look the same in the text. The finish reason is what separates them. Strict graders then turn a cut-off reply into a wrong answer, because the required final line was never generated. That is why a too-small cap lowers accuracy without the server reporting an error.

## General rule for a later model

Use this for every model. Do not pick a new token number per model.

1. If the paper or model card for that model publishes a generation budget, pass that budget and write it on the result file. Gemma 4 does not publish one for GPQA, so this step does not apply to the 43.4 figure.
2. If it does not, do not send a client-side `max_tokens`. Let the model stop on its own stop token, or when the prompt plus the reply fills the server context window. That is the policy Epoch states as their default ("no maximum"), bounded by whatever context the server was started with. It is also what this vLLM build does when `max_tokens` is omitted: it sets the allowance to `max_model_len - prompt_length`.
3. Record `finish_reason` on every item. `length` means the reply was cut. Do not treat a cut reply as a finished answer.
4. Keep strict scoring: no extractable choice means incorrect, which matches simple-evals and Epoch. Also report two extra numbers: how many items have `finish_reason=length`, and accuracy on the items that stopped normally. If the truncated count is not near zero, the run is not comparable to a published accuracy, for this model or the next one.
5. Treat the server context length as a machine limit, not as a benchmark constant. A larger `--max-model-len` gives a thinking model more room and uses more KV cache, so fewer sequences fit at once. Restart the server after changing it. Do not label 8192, or any other window, as the official GPQA length.

In this repo, `./scripts/eval_gpqa` follows step 2 unless you pass `--max-tokens`. A capped run is named `t<number>`; an uncapped run is named `fullctx`. The report line `truncated by context window` is the count from step 4.
