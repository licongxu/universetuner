"""Build MaxText's parquet inputs from the canonical VerifiableQFT snapshot."""

import ast
import json
from pathlib import Path
import re
import warnings

DIRECTORIES = {
    "easy": "qft_easy_single_step",
    "medium": "qft_medium_single_step",
    "hard": "qft_hard_multi_step",
}
CODE_BLOCK = re.compile(r"```(?:python|py)\s*\n(.*?)```|\\begin\{python\}(.*?)\\end\{python\}", re.S | re.I)


def code_block(text: str) -> str | None:
    """Read the last Python block, including the upstream LaTeX form."""
    for match in reversed(list(CODE_BLOCK.finditer(text))):
        block = (match[1] or match[2] or "").strip()
        if block:
            return block
    return None


def _signature(source: str, name: str) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(code_block(source) or source)
    function = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name),
        None,
    )
    if function is None:
        raise ValueError(f"Missing reference function {name}")
    # Bodies and return values are privileged. Include only the callable signature.
    function.body = [ast.Pass()]
    function.decorator_list = []
    return ast.unparse(function).split(":\n", 1)[0]


def read_split(root: Path, split: str) -> list[dict[str, str]]:
    """Preserve official split membership and use difficulty-qualified IDs."""
    rows = []
    for difficulty, directory in DIRECTORIES.items():
        paths = sorted((root / directory / split).glob("*.json"))
        if not paths:
            raise ValueError(f"No {split} problems in {root / directory}")
        for path in paths:
            problem = json.loads(path.read_text())
            details = problem["problem_details"]
            verifier = details["test"]
            if isinstance(verifier, str):
                verifier = json.loads(verifier)
            name = verifier["function_name"]
            try:
                signature = _signature(details["Code"], name)
            except (SyntaxError, ValueError):
                signature = name
            question = (
                f"{details['Problem Statement']}\n\n"
                f"{details.get('Answer Requirements', '')}\n\n"
                "Give a derivation and your final answer, then provide one fenced Python "
                f"implementation. Use the required function: {signature}"
            )
            reference = "\n\n".join(str(details[field]) for field in ("Solution", "Answer", "Code"))
            rows.append({
                "key": f"{difficulty}/{problem['problem_id']}",
                "question": question,
                "expert": reference,
                "verifier": json.dumps(verifier, ensure_ascii=False),
            })
    if len({row["key"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate difficulty-qualified IDs in {split}")
    return rows


def prepare_data(root: Path, output: Path) -> dict[str, int]:
    import pyarrow as pa
    import pyarrow.parquet as parquet

    train = read_split(root, "train")
    evaluation = read_split(root, "val")
    if {row["key"] for row in train} & {row["key"] for row in evaluation}:
        raise ValueError("Training and validation problems overlap")
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("validation", evaluation)):
        target = output / f"{name}.parquet"
        temporary = target.with_suffix(".parquet.tmp")
        parquet.write_table(pa.Table.from_pylist(rows), temporary, compression="zstd")
        temporary.replace(target)
    return {"train": len(train), "validation": len(evaluation)}


def format_prompt(tokenizer, text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
    )


def process_data(dataset_name, model_tokenizer, template_config, tmvp_config, row):
    """MaxText callback. Keep privileged context separate from rollout prompts."""
    del dataset_name, template_config, tmvp_config
    return {
        "prompts": format_prompt(model_tokenizer, row["question"]),
        "question": row["question"],
        "verifier": row["verifier"],
        "key": row["key"],
    }
