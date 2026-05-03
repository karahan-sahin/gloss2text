"""Fine-tune mBART for Gloss → Text translation.

Supports both Phoenix-2014T (German) and CSL-Daily (Chinese).
Pre-split train/dev CSVs are used directly — no random val split needed.
Evaluation reports BLEU-1..4 and ROUGE-L; best checkpoint saved by BLEU-4.

Usage:
    python train_gloss2text.py --dataset phoenix --data_dir data/Phoenix2014T
    python train_gloss2text.py --dataset csl     --data_dir data/CSL_Daily
"""
import argparse
import os

import torch
import wandb
from transformers import (
    MBartForConditionalGeneration,
    MBartTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from src.dataset import DATASET_LANG, GlossTextDataset, load_csv
from src.model import apply_lora
from src.trainer import make_compute_metrics

DATASET_LEVEL = {"phoenix": "word", "csl": "char"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gloss→Text fine-tuning")
    p.add_argument("--dataset", choices=["phoenix", "csl"], required=True)
    p.add_argument("--data_dir", required=True, help="Directory with train/dev/test CSVs")
    p.add_argument("--model_name", default="facebook/mbart-large-cc25")
    p.add_argument("--save_dir", default=None, help="Defaults to checkpoints/gloss2text/<dataset>")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--max_src_len", type=int, default=128)
    p.add_argument("--max_tgt_len", type=int, default=128)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--print_n", type=int, default=5,
                   help="SRC/REF/HYP samples printed after each eval epoch")
    p.add_argument("--wandb_project", default="gloss2text",
                   help="W&B project name (set to 'none' to disable)")
    # LoRA
    p.add_argument("--use_lora", action="store_true", help="Enable LoRA adapters")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument("--lora_target_modules", nargs="+",
                   default=["q_proj", "v_proj"],
                   help="mBART linear layers to adapt: q_proj v_proj k_proj out_proj fc1 fc2")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    save_dir = args.save_dir or f"checkpoints/gloss2text/{args.dataset}"
    os.makedirs(save_dir, exist_ok=True)

    lang  = DATASET_LANG[args.dataset]
    level = DATASET_LEVEL[args.dataset]
    print(f"Dataset : {args.dataset}  |  lang: {lang}  |  level: {level}")

    # ------------------------------------------------------------------ wandb
    use_wandb = args.wandb_project.lower() != "none"
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=f"gloss2text-{args.dataset}",
            config=vars(args),
        )

    # ------------------------------------------------------------------ model
    print(f"Loading {args.model_name} …")
    tokenizer = MBartTokenizer.from_pretrained(args.model_name)
    model = MBartForConditionalGeneration.from_pretrained(args.model_name)
    model.config.forced_bos_token_id = tokenizer.lang_code_to_id[lang]

    if args.use_lora:
        model = apply_lora(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=args.lora_target_modules,
        )

    # ------------------------------------------------------------------ data
    train_df = load_csv(os.path.join(args.data_dir, "train.csv"))
    dev_df   = load_csv(os.path.join(args.data_dir, "dev.csv"))
    print(f"Train: {len(train_df)}  |  Dev: {len(dev_df)}")

    train_ds = GlossTextDataset(train_df, tokenizer, lang, "gloss2text", args.max_src_len, args.max_tgt_len)
    dev_ds   = GlossTextDataset(dev_df,   tokenizer, lang, "gloss2text", args.max_src_len, args.max_tgt_len)

    # ------------------------------------------------------------------ training args
    training_args = Seq2SeqTrainingArguments(
        output_dir=save_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="bleu4",
        greater_is_better=True,
        predict_with_generate=True,
        generation_max_length=args.max_new_tokens,
        generation_num_beams=args.num_beams,
        dataloader_num_workers=args.num_workers,
        include_inputs_for_metrics=True,
        fp16=torch.cuda.is_available(),
        save_total_limit=2,
        logging_steps=50,
        report_to="wandb" if use_wandb else "none",
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        tokenizer=tokenizer,
        compute_metrics=make_compute_metrics(tokenizer, "gloss2text", level, args.print_n),
    )

    trainer.train()


if __name__ == "__main__":
    main()
