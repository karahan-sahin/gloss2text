from typing import Callable

import numpy as np
from transformers import MBartTokenizer

from .metrics import wer
from .utils.metrics import bleu, rouge  # type: ignore[import]


def make_compute_metrics(
    tokenizer: MBartTokenizer,
    task: str,
    level: str = "word",
    print_n: int = 0,
) -> Callable:
    """
    Returns a compute_metrics function for HuggingFace Seq2SeqTrainer.

    task:    "gloss2text" → BLEU-1..4 + ROUGE-L
             "text2gloss" → WER
    level:   "word" | "char"
    print_n: SRC/REF/HYP triples to print after each eval epoch (0 = off)

    Requires include_inputs_for_metrics=True in Seq2SeqTrainingArguments
    so that eval_preds.inputs carries the source token ids.
    """
    assert task in ("gloss2text", "text2gloss")

    def compute_metrics(eval_preds):
        preds  = eval_preds.predictions
        labels = eval_preds.label_ids
        inputs = getattr(eval_preds, "inputs", None)

        # with return_dict_in_generate=True, preds is a tuple (sequences, …)
        if isinstance(preds, tuple):
            preds = preds[0]

        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

        label_ids = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_refs = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        if print_n > 0:
            decoded_inputs = (
                tokenizer.batch_decode(inputs, skip_special_tokens=True)
                if inputs is not None else [""] * len(decoded_preds)
            )
            print("\n--- sample predictions ---")
            for i in range(min(print_n, len(decoded_preds))):
                print(f"  SRC : {decoded_inputs[i]}")
                print(f"  REF : {decoded_refs[i]}")
                print(f"  HYP : {decoded_preds[i]}")
                print()

        if task == "gloss2text":
            bleu_dict = bleu(references=decoded_refs, hypotheses=decoded_preds, level=level)
            rouge_score = rouge(references=decoded_refs, hypotheses=decoded_preds, level=level)
            for k, v in bleu_dict.items():
                print("{} {:.2f}".format(k, v))
            print("ROUGE: {:.2f}".format(rouge_score))
            return {**bleu_dict, "rouge": rouge_score}
        else:
            val_wer = wer(decoded_preds, decoded_refs)
            return {"wer": val_wer}

    return compute_metrics
