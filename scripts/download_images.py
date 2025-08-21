import pandas as pd
import requests
import os
from PIL import Image
from io import BytesIO
from tqdm import tqdm

def download_images(num_images=None, output_dir="images", target_size=(800, 800)):
    os.makedirs(output_dir, exist_ok=True)
    
    df = pd.read_csv("/Users/sankariraja/Desktop/Project/visual_search/data/photos_url.csv")
    if num_images:
        df = df.head(num_images)
    
    records = []
    print(f"downloading {len(df)} images to {output_dir}")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        try:
            photo_id = idx + 1
            filename = f"{(idx+1):04d}.jpg"
            output_path = os.path.join(output_dir, filename)
            
            response = requests.get(row['photo_image_url'], timeout=10)
            if response.status_code == 200:
                img = Image.open(BytesIO(response.content))
                if img.mode in ('RGBA', 'P'):
                    img = img.convert('RGB')
                img.thumbnail(target_size, Image.Resampling.LANCZOS)
                img.save(output_path, 'JPEG', quality=85, optimize=True)

                records.append({
                    "photo_id": photo_id,
                    "photo_image_url": row['photo_image_url'],
                    "local_path": output_path
                })
                
            pd.DataFrame(records).to_csv("/Users/sankariraja/Desktop/Project/visual_search/data/photos_final.csv", index=False)
        except Exception as e:
            print(f"error downloading image: {idx+1}")
            continue

if __name__ == "__main__":
    download_images(num_images=7000, output_dir="/Users/sankariraja/Desktop/Project/visual_search/data/images/")