import os
import random

import numpy as np
import torch
from fashion_clip.fashion_clip import FashionCLIP
from tqdm import tqdm

dataset = "baby"
IMAGES_PATH = f"./data/{dataset}/images"
EMBEDDINGS_PATH = f"./data/{dataset}/embeddings"
LAST = 7  # last q_id
BATCH_ITEM_SIZE = 120  # number of items to process per batch
NUM_GEN = 1  # number of generated images per item


def seed_everything(seed: int = 42):
    # set random seeds for reproducibility
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)  # type: ignore
    torch.backends.cudnn.deterministic = True  # type: ignore
    torch.backends.cudnn.benchmark = True  # type: ignore


def main():
    fclip = FashionCLIP("fashion-clip")  # initialize FashionCLIP model
    item_ids = list(range(LAST + 1))  # all item IDs to process

    # process items in batches with progress bar
    for batch_start in tqdm(
        range(0, len(item_ids), BATCH_ITEM_SIZE), desc="Encoding batched items"
    ):
        batch_ids = item_ids[batch_start : batch_start + BATCH_ITEM_SIZE]

        # build list of image file paths for batch, for each generation version
        image_paths = [
            f"{IMAGES_PATH}/basic_{j}/query_{item_id}.jpg"
            for item_id in batch_ids
            for j in range(NUM_GEN)
        ]

        # encode images to get embeddings, process in large batches for speed
        image_embeddings = fclip.encode_images(image_paths, batch_size=1024)

        # reshape embeddings to (batch_size, NUM_GEN, embedding_dim)
        image_embeddings = image_embeddings.reshape(-1, NUM_GEN, 512)

        # save embeddings per item as separate files
        for idx, item_id in enumerate(batch_ids):
            save_path = os.path.join(EMBEDDINGS_PATH, f"{item_id}.pth")
            torch.save(image_embeddings[idx], save_path)


if __name__ == "__main__":
    seed_everything()  # set seed for reproducibility
    main()
