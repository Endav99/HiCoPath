import argparse
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoProcessor, CLIPModel


def encode_texts(model, processor, texts: list[str], device: torch.device) -> torch.Tensor:
    inputs = processor(text=texts, padding=True, truncation=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        features = model.get_text_features(**inputs)
        features = torch.nn.functional.normalize(features, dim=-1)
    return features.cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="vinid/plip")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    df = pd.read_excel(args.input, sheet_name="PAT")
    required = {"category_name", "root_text", "attribute_id", "attribute_name", "description_id", "description_text"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing PAT columns: {sorted(missing)}")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(args.model).to(device).eval()
    processor = AutoProcessor.from_pretrained(args.model)
    categories = []
    max_k = 0
    max_j = 0
    text_dim = None
    for category_name, category_df in df.groupby("category_name", sort=False):
        root_text = str(category_df.iloc[0]["root_text"])
        root = encode_texts(model, processor, [root_text], device)[0]
        text_dim = int(root.shape[0])
        attrs = []
        for attribute_id, attr_df in category_df.groupby("attribute_id", sort=True):
            attribute_name = str(attr_df.iloc[0]["attribute_name"])
            attribute = encode_texts(model, processor, [attribute_name], device)[0]
            descriptions = attr_df.sort_values("description_id")["description_text"].astype(str).tolist()
            desc_features = encode_texts(model, processor, descriptions, device)
            attrs.append((attribute, desc_features))
            max_j = max(max_j, len(descriptions))
        max_k = max(max_k, len(attrs))
        categories.append((str(category_name), root, attrs))
    c = len(categories)
    root_tensor = torch.zeros(c, text_dim)
    attr_tensor = torch.zeros(c, max_k, text_dim)
    desc_tensor = torch.zeros(c, max_k, max_j, text_dim)
    attr_mask = torch.zeros(c, max_k, dtype=torch.bool)
    desc_mask = torch.zeros(c, max_k, max_j, dtype=torch.bool)
    names = []
    for ci, (name, root, attrs) in enumerate(categories):
        names.append(name)
        root_tensor[ci] = root
        for ki, (attr, desc) in enumerate(attrs):
            attr_tensor[ci, ki] = attr
            attr_mask[ci, ki] = True
            desc_tensor[ci, ki, : desc.shape[0]] = desc
            desc_mask[ci, ki, : desc.shape[0]] = True
    payload = {
        "category_names": names,
        "root": root_tensor,
        "attributes": attr_tensor,
        "descriptions": desc_tensor,
        "attribute_mask": attr_mask,
        "description_mask": desc_mask,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(f"{output}\t{len(names)}\t{text_dim}")


if __name__ == "__main__":
    main()
