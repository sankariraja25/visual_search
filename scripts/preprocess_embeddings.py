import argparse, os, json
import numpy as np
import pandas as pd
from PIL import Image
import open_clip
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_embedder(model_name="ViT-L-14", pretrained="openai"):
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=DEVICE)
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()
    return model, tokenizer, preprocess

CAPTIONER_NAME = "Salesforce/blip-image-captioning-large"
cap_processor = BlipProcessor.from_pretrained(CAPTIONER_NAME)
cap_model = BlipForConditionalGeneration.from_pretrained(CAPTIONER_NAME).to(DEVICE).eval()


@torch.inference_mode()
def caption_image(img: Image.Image, max_len=20):
    inputs = cap_processor(images=img, return_tensors="pt").to(DEVICE)
    out = cap_model.generate(**inputs, max_new_tokens=max_len)
    return cap_processor.decode(out[0], skip_special_tokens=True)


@torch.inference_mode()
def embed_text(model, tokenizer, text_list):
    tokens = tokenizer(text_list)
    with torch.no_grad():
        text = tokens.to(DEVICE)
        feats = model.encode_text(text)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.float().cpu().numpy()


@torch.inference_mode()
def embed_images(model, preprocess, paths):
    ims = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        ims.append(preprocess(img))
    ims = torch.stack(ims).to(DEVICE)
    with torch.no_grad():
        feats = model.encode_image(ims)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.float().cpu().numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="/Users/sankariraja/Desktop/Project/visual_search/data/photos_final.csv")
    ap.add_argument("--img_dir", default="/Users/sankariraja/Desktop/Project/visual_search/data/images")
    ap.add_argument("--out_dir", default="/Users/sankariraja/Desktop/Project/visual_search/embeddings")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()


    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    model, tokenizer, preprocess = load_embedder()

    df["image_path"] = df["local_path"].apply(lambda u: os.path.join(args.img_dir, u))
    print(df["image_path"].head())
    df = df[df["image_path"].map(os.path.exists)].reset_index(drop=True)


    all_embs = []
    captions = []
    for i in range(0, len(df), args.batch):
        batch_paths = df["image_path"].iloc[i:i+args.batch].tolist()
        embs = embed_images(model, preprocess, batch_paths)
        all_embs.append(embs)
        for p in batch_paths:
            try:
                cap = caption_image(Image.open(p).convert("RGB"))
            except Exception:
                cap = ""
            captions.append(cap)
        print(f"processed {i+len(batch_paths)}/{len(df)}")


    E = np.vstack(all_embs).astype(np.float16)
    np.memmap(os.path.join(args.out_dir, "embeddings.f16.memmap"), dtype=np.float16, mode="w+", shape=E.shape)[:] = E
    with open(os.path.join(args.out_dir, "shape.json"), "w") as f:
        json.dump({"n": int(E.shape[0]), "d": int(E.shape[1])}, f)

    meta = df[["local_path", "image_path"]].copy()
    meta["image_id"] = meta["image_path"].apply(lambda p: os.path.splitext(os.path.basename(p))[0])
    meta["caption"] = captions
    meta.to_parquet("/Users/sankariraja/Desktop/Project/visual_search/metadata/images.parquet", index=False)
