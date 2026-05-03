from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import MBartForConditionalGeneration, MBartTokenizer


class CrossAttentionExtractor:
    """
    Extracts encoder-decoder cross-attention from MBartForConditionalGeneration.

    Temporarily forces eager attention so outputs.cross_attentions is populated;
    SDPA and flash_attention_2 implementations silently drop attention weights.
    Returns per-layer (num_heads, tgt_len, src_len) arrays.
    """

    def __init__(
        self,
        model: MBartForConditionalGeneration,
        tokenizer: MBartTokenizer,
    ):
        self.model = model
        self.tokenizer = tokenizer

    @torch.no_grad()
    def extract(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        generated_ids: Optional[torch.Tensor] = None,
        *,
        labels: Optional[torch.Tensor] = None,
    ) -> List[np.ndarray]:
        """
        Return per-layer cross-attention as a list of
        (num_heads, tgt_len, src_len) arrays.

        input_ids / attention_mask: tokenized source (batch=1).
        generated_ids: output of model.generate() — labels derived automatically.
        labels: ground-truth label ids (pad already replaced with -100); takes
                priority over generated_ids when both are supplied.
        """
        if labels is None:
            if generated_ids is None:
                raise ValueError("Provide either generated_ids or labels.")
            labels = generated_ids.clone()
            labels[labels == self.tokenizer.pad_token_id] = -100

        self.model.eval()

        # Eager attention is required to get cross_attentions back;
        # SDPA / flash_attention_2 silently drop them.
        old_impl = getattr(self.model.config, "_attn_implementation", "eager")
        self.model.config._attn_implementation = "eager"

        try:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                return_dict=True,
                output_attentions=True,
                use_cache=False,
            )
        finally:
            self.model.config._attn_implementation = old_impl

        if not outputs.cross_attentions:
            raise ValueError(
                "Model returned no cross_attentions. "
                "Try loading with attn_implementation='eager'."
            )

        # cross_attentions: tuple[num_layers] of (batch, num_heads, tgt_len, src_len)
        return [
            layer[0].cpu().numpy()
            for layer in outputs.cross_attentions
            if layer is not None
        ]

    def mean_heads(self, weights: List[np.ndarray]) -> List[np.ndarray]:
        """Average over attention heads per layer → (tgt_len, src_len) each."""
        return [w.mean(axis=0) for w in weights]

    def mean_layers(self, weights: List[np.ndarray]) -> np.ndarray:
        """Average over all layers and heads → (tgt_len, src_len)."""
        return np.stack([w.mean(axis=0) for w in weights]).mean(axis=0)


class CrossAttentionVisualizer:
    """Heatmap visualizations of cross-attention weights."""

    # TODO: Fix token spans (merge attention weights for subword tokens back into whole words).
    def __init__(self, figsize: Tuple[int, int] = (10, 6)):
        self.figsize = figsize

    def _draw_heatmap(
        self,
        ax: plt.Axes,
        attn: np.ndarray,
        src_tokens: List[str],
        tgt_tokens: List[str],
        title: str,
        fontsize: int = 9,
    ) -> None:
        attn = attn[: len(tgt_tokens), : len(src_tokens)]
        vmax = float(attn.max()) or 1.0
        im = ax.imshow(attn, aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(len(src_tokens)))
        ax.set_yticks(range(len(tgt_tokens)))
        ax.set_xticklabels(src_tokens, rotation=45, ha="right", fontsize=fontsize)
        ax.set_yticklabels(tgt_tokens, fontsize=fontsize)
        ax.set_xlabel("Source tokens", fontsize=fontsize + 1)
        ax.set_ylabel("Target tokens", fontsize=fontsize + 1)
        ax.set_title(title, fontsize=fontsize + 1)

    def plot_single_layer(
        self,
        attention: np.ndarray,
        src_tokens: List[str],
        tgt_tokens: List[str],
        layer_idx: int = 0,
        head: Optional[int] = None,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """attention: (num_heads, tgt_len, src_len) or (tgt_len, src_len). head=None → mean."""
        if attention.ndim == 3:
            attn = attention[head] if head is not None else attention.mean(axis=0)
            head_str = f"head {head}" if head is not None else "mean heads"
        else:
            attn, head_str = attention, "pre-averaged"
        title = f"Layer {layer_idx} — {head_str}"

        fig, ax = plt.subplots(figsize=self.figsize)
        self._draw_heatmap(ax, attn, src_tokens, tgt_tokens, title)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_all_layers(
        self,
        weights: List[np.ndarray],
        src_tokens: List[str],
        tgt_tokens: List[str],
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """One subplot per decoder layer, averaged over heads."""
        if not weights:
            raise ValueError("weights is empty — no cross-attention layers to plot.")
        n = len(weights)
        cols = min(n, 3)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(
            rows, cols,
            figsize=(self.figsize[0] * cols, self.figsize[1] * rows),
        )
        axes_flat = np.array(axes).flatten()

        for i, w in enumerate(weights):
            self._draw_heatmap(
                axes_flat[i], w.mean(axis=0),
                src_tokens, tgt_tokens,
                title=f"Layer {i}", fontsize=8,
            )
        for ax in axes_flat[n:]:
            ax.axis("off")

        fig.suptitle("Cross-Attention — all layers (mean over heads)", fontsize=12)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_all_heads(
        self,
        attention: np.ndarray,
        src_tokens: List[str],
        tgt_tokens: List[str],
        layer_idx: int = 0,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """One subplot per attention head for a single decoder layer."""
        if attention.ndim < 3 or attention.shape[0] == 0:
            raise ValueError("attention must have shape (num_heads, tgt_len, src_len) with at least one head.")
        num_heads = attention.shape[0]
        cols = min(num_heads, 4)
        rows = (num_heads + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        axes_flat = np.array(axes).flatten()

        for h in range(num_heads):
            self._draw_heatmap(
                axes_flat[h], attention[h],
                src_tokens, tgt_tokens,
                title=f"Head {h}", fontsize=7,
            )
        for ax in axes_flat[num_heads:]:
            ax.axis("off")

        fig.suptitle(f"Cross-Attention — layer {layer_idx} — all heads", fontsize=12)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_mean_attention(
        self,
        weights: List[np.ndarray],
        src_tokens: List[str],
        tgt_tokens: List[str],
        save_path: Optional[str] = None,
        minmax: Optional[bool] = True,
    ) -> plt.Figure:
        """Single heatmap averaged over all layers and heads."""
        mean_attn = np.stack([w.mean(axis=0) for w in weights]).mean(axis=0)
        if minmax is not None:
            # minmax scale
            minmax = (mean_attn.min(), mean_attn.max())
            mean_attn = (mean_attn - minmax[0]) / (minmax[1] - minmax[0])
        fig, ax = plt.subplots(figsize=self.figsize)
        self._draw_heatmap(
            ax, mean_attn, src_tokens, tgt_tokens,
            title="Cross-Attention — mean over all layers & heads",
        )
        # annotate min/max values for all attention weights
        for i in range(mean_attn.shape[0]):
            for j in range(mean_attn.shape[1]):
                val = mean_attn[i, j]
                val_display = f"{val:.2f}"
                ax.text(j, i, val_display, ha="center", va="center", fontsize=6, color="white")
                
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig
