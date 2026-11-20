"""MaxText's dataset callback for OPSD."""

from universetuner.qft.data import format_prompt, process_data as process_qft
from universetuner.qft.opsd import privileged_question


def process_data(dataset_name, model_tokenizer, template_config, tmvp_config, row):
    inputs = process_qft(dataset_name, model_tokenizer, template_config, tmvp_config, row)
    inputs["teacher_prompt"] = format_prompt(
        model_tokenizer, privileged_question(inputs["question"], row["expert"]),
    )
    return inputs
