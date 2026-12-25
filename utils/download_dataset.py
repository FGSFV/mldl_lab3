import os
import zipfile
import io
import requests

def download_and_extract(url="http://cs231n.stanford.edu/tiny-imagenet-200.zip", extract_to="dataset"):
    target_dir = os.path.join(extract_to, "tiny-imagenet-200")
    if os.path.exists(target_dir):
        print(f"Dataset già presente in {target_dir}, salto il download.")
        return

    os.makedirs(extract_to, exist_ok=True)
    print("Download di Tiny-ImageNet in corso (~237 MB)...")
    response = requests.get(url)
    response.raise_for_status()

    print("Estrazione dei file nella cartella dataset/...")
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        z.extractall(extract_to)
    print("Dataset pronto!")

if __name__ == "__main__":
    download_and_extract()