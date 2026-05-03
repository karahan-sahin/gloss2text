from typing import List, Optional

from transformers import MBartForConditionalGeneration, MBartTokenizer

DEFAULT_MODEL = "facebook/mbart-large-cc25"

# Sensible defaults: q/v projections in all attention layers
DEFAULT_LORA_TARGET_MODULES = ["q_proj", "v_proj"]


def load_pretrained(model_name: str = DEFAULT_MODEL):
    """Load mBART model and tokenizer from HuggingFace Hub (or a local path)."""
    tokenizer = MBartTokenizer.from_pretrained(model_name)
    model = MBartForConditionalGeneration.from_pretrained(model_name)
    return model, tokenizer


def apply_lora(
    model: MBartForConditionalGeneration,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
    target_modules: Optional[List[str]] = None,
    bias: str = "none",
) -> MBartForConditionalGeneration:
    """
    Wrap model with LoRA adapters using HuggingFace PEFT.

    Available target_modules for mBART: q_proj, k_proj, v_proj,
    out_proj, fc1, fc2, lm_head.
    Default targets q_proj + v_proj (standard LoRA for seq2seq).

    Returns the PEFT-wrapped model; call model.print_trainable_parameters()
    to see the parameter reduction.
    """
    from peft import LoraConfig, TaskType, get_peft_model

    config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules or DEFAULT_LORA_TARGET_MODULES,
        bias=bias,
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model
