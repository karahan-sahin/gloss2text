import warnings
from typing import Dict

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import MBartTokenizer
from src.utils.phoenix_cleanup import clean_phoenix_2014_trans

# mBART language codes for each dataset
DATASET_LANG: Dict[str, str] = {
    "phoenix": "de_DE",
    "csl": "zh_CN",
}


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["text", "gloss"])
    # lower glosses
    return df.dropna(subset=["text", "gloss"]).reset_index(drop=True)


class GlossTextDataset(Dataset):
    """
    Pre-tokenized dataset for gloss2text or text2gloss.

    Sources and targets are tokenized once at construction time.
    direction: "gloss2text" | "text2gloss"
    lang:      mBART language code, e.g. "de_DE" or "zh_CN"
    """

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: MBartTokenizer,
        lang: str,
        direction: str = "gloss2text",
        max_src_len: int = 128,
        max_tgt_len: int = 128,
        use_lowercase: bool = True,
        use_cleaning: bool  = True,
    ):
        assert direction in ("gloss2text", "text2gloss")

        if use_lowercase:
            df["gloss"] = df["gloss"].str.lower()
        if use_cleaning:
            if lang == "de_DE": df['gloss'] = df['gloss'].apply(clean_phoenix_2014_trans)
            
        if direction == "gloss2text":
            sources = df["gloss"].astype(str).tolist()
            targets = df["text"].astype(str).tolist()
        else:
            sources = df["text"].astype(str).tolist()
            targets = df["gloss"].astype(str).tolist()
            

        tokenizer.src_lang = lang
        tokenizer.tgt_lang = lang

        src_enc = tokenizer(
            sources,
            max_length=max_src_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        # as_target_tokenizer appends the tgt_lang token (required by mBART)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with tokenizer.as_target_tokenizer():
                tgt_enc = tokenizer(
                    targets,
                    max_length=max_tgt_len,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt",
                )

        labels = tgt_enc["input_ids"].clone()
        labels[labels == tokenizer.pad_token_id] = -100

        self.input_ids = src_enc["input_ids"]
        self.attention_mask = src_enc["attention_mask"]
        self.labels = labels

        # keep raw strings for attention visualisation
        self.sources = sources
        self.targets = targets

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }
