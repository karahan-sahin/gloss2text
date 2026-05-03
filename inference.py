"""Run inference and visualize cross-attention.

Examples:
    # gloss → text (Phoenix)
    python inference.py \\
        --checkpoint checkpoints/gloss2text/phoenix \\
        --dataset phoenix --mode gloss2text \\
        --input "JETZT WETTER MORGEN DONNERSTAG"

    # text → gloss (CSL)
    python inference.py \\
        --checkpoint checkpoints/text2gloss/csl \\
        --dataset csl --mode text2gloss \\
        --input "你们好！" --layer 5
"""
import argparse
import os

import torch
from transformers import MBartForConditionalGeneration, MBartTokenizer

from src.attention import CrossAttentionExtractor, CrossAttentionVisualizer
from src.dataset import DATASET_LANG


def word_tokens(ids, tokenizer, skip_special_tokens=True):
    """
    Return words reconstructed from SentencePiece tokens and their start indices.

    Example:
        ['▁hel', 'l', 'o', '▁wor', 'l', 'd'] -> ['hello', 'world']
        returned text -> "hello world"
    """
    raw = tokenizer.convert_ids_to_tokens(
        ids,
        skip_special_tokens=skip_special_tokens
    )

    words, indices = [], []
    current = ""
    current_start = None

    for i, t in enumerate(raw):
        if not t:
            continue

        if t.startswith("▁"):
            if current:
                words.append(current)
                indices.append(current_start)

            current = t[1:]
            current_start = i
        else:
            current += t

    if current:
        words.append(current)
        indices.append(current_start)

    return words, indices


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Saved model directory")
    p.add_argument("--dataset", choices=["phoenix", "csl"], required=True)
    p.add_argument("--mode", choices=["gloss2text", "text2gloss"], required=True)
    p.add_argument("--input", required=True, help="Input sentence")
    p.add_argument("--out_dir", default="attention_plots")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--layer", type=int, default=None,
                   help="Decoder layer for per-head plot (default: last)")
    p.add_argument("--generated", type=str, default=None,
                   help="Comma-separated generated output tokens (for attention extraction without generation)")
    p.add_argument("--head", type=int, default=None,
                   help="Specific attention head (default: mean over heads)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    lang = DATASET_LANG[args.dataset]

    # ------------------------------------------------------------------ load
    print(f"Loading checkpoint from {args.checkpoint} …")
    tokenizer = MBartTokenizer.from_pretrained(args.checkpoint)
    model = MBartForConditionalGeneration.from_pretrained(args.checkpoint).to(device)
    model.eval()

    tokenizer.src_lang = lang
    tokenizer.tgt_lang = lang
    forced_bos = tokenizer.lang_code_to_id[lang]

    # ------------------------------------------------------------------ encode
    inputs = tokenizer(
        args.input,
        return_tensors="pt",
        max_length=128,
        truncation=True,
    ).to(device)

    # ------------------------------------------------------------------ generate
    print(f"Input  [{args.mode.split('2')[0]}]: {args.input}")
    generated_tokens = model.generate(
        **inputs,
        forced_bos_token_id=forced_bos,
        max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams,
    )
    decoded = tokenizer.decode(generated_tokens[0], skip_special_tokens=True)
    print(f"Generated [text]: {decoded}")
    if args.generated:
        generated_tokens = tokenizer(args.generated, add_special_tokens=False).input_ids
        generated_tokens = torch.tensor([generated_tokens], device=device)
        decoded = args.generated
        print(f"Reference [{args.mode.split('2')[1]}]: {decoded}")

    if not decoded.strip():
        print("Empty output — nothing to visualize.")
        return

    # ------------------------------------------------------------------ extract attention
    extractor = CrossAttentionExtractor(model, tokenizer)
    weights = extractor.extract(inputs["input_ids"], inputs["attention_mask"], generated_tokens)

    if not weights:
        print("No cross-attention weights returned — skipping visualisation.")
        return

    src_tokens, src_idx = word_tokens(inputs["input_ids"][0], tokenizer)
    print(f"Source tokens ({len(src_tokens)}): {src_tokens}; indices: {src_idx}")
    tgt_tokens, tgt_idx = word_tokens(generated_tokens[0], tokenizer)

    # Slice attention to word-boundary positions only: (heads, tgt_len, src_len) → (heads, |tgt_idx|, |src_idx|)
    vis_weights = [w[:, tgt_idx, :][:, :, src_idx] for w in weights]

    # ------------------------------------------------------------------ visualize
    viz = CrossAttentionVisualizer()
    target_layer = args.layer if args.layer is not None else len(vis_weights) - 1

    viz.plot_all_layers(
        vis_weights, src_tokens, tgt_tokens,
        save_path=os.path.join(args.out_dir, "all_layers.png"),
    )
    print(f"Saved → {args.out_dir}/all_layers.png")

    viz.plot_mean_attention(
        vis_weights, src_tokens, tgt_tokens,
        save_path=os.path.join(args.out_dir, "mean_attention.png"),
    )
    print(f"Saved → {args.out_dir}/mean_attention.png")

    viz.plot_single_layer(
        vis_weights[target_layer], src_tokens, tgt_tokens,
        layer_idx=target_layer, head=args.head,
        save_path=os.path.join(args.out_dir, f"layer_{target_layer}.png"),
    )
    print(f"Saved → {args.out_dir}/layer_{target_layer}.png")

    viz.plot_all_heads(
        vis_weights[target_layer], src_tokens, tgt_tokens,
        layer_idx=target_layer,
        save_path=os.path.join(args.out_dir, f"layer_{target_layer}_all_heads.png"),
    )
    print(f"Saved → {args.out_dir}/layer_{target_layer}_all_heads.png")


if __name__ == "__main__":
    main()
