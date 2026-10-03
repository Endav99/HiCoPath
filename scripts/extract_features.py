import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, CLIPModel


def encode_slide(model, processor, patch_paths: list[Path], batch_size: int, device: torch.device) -> torch.Tensor:
    outputs = []
    for start in range(0, len(patch_paths), batch_size):
        paths = patch_paths[start : start + batch_size]
        images = [Image.open(path).convert("RGB") for path in paths]
        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            features = model.get_image_features(**inputs)
            features = torch.nn.functional.normalize(features, dim=-1)
        outputs.append(features.cpu())
        for image in images:
            image.close()
    if not outputs:
        raise ValueError("No patches found")
    return torch.cat(outputs, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="vinid/plip")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(args.model).to(device).eval()
    processor = AutoProcessor.from_pretrained(args.model)
    patch_root = Path(args.patch_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for slide_dir in sorted(p for p in patch_root.iterdir() if p.is_dir()):
        patch_paths = sorted(slide_dir.glob("*.png"))
        if not patch_paths:
            continue
        features = encode_slide(model, processor, patch_paths, args.batch_size, device)
        torch.save({"features": features, "patch_paths": [str(p) for p in patch_paths]}, output_dir / f"{slide_dir.name}.pt")
        print(f"{slide_dir.name}\t{features.shape[0]}\t{features.shape[1]}")


if __name__ == "__main__":
    main()
