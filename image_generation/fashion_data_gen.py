import argparse
import os

import torch
from model import BatchGSDF

BATCH_SIZE = 8  # batch size for processing prompts
WIDTH = 512  # image width
HEIGHT = 512  # image height
INFERENCE_STEP = 30  # number of diffusion steps for generation

# load dataset prompts
dataset = "baby"
items = torch.load(f"./data/{dataset}/qid2q.pt")

gen_img_save_path = f"./data/{dataset}/images/"
gen_embed_save_path = f"./data/{dataset}/embeddings/"


def main(args):
    number_gpu = args.number_gpu
    image_id = args.image_id if args.image_id is not None else number_gpu
    print(image_id)

    # model config for BatchGSDF pipeline
    model_config = {
        "number_gpu": number_gpu,
        "sd_version": "2.1",
        "scheduler": "DPMSolverMultistep",
        "clip_model_name": "patrickjohncyh/fashion-clip",
    }

    # initialize model pipeline on specified GPU
    pipe = BatchGSDF(model_config).to(f"cuda:{number_gpu}")
    print(f"total query  : {len(items)}, total batch : {len(items)//BATCH_SIZE}")

    # generate images in batches
    for i in range(0, len(items), BATCH_SIZE):
        last = min(len(items), i + BATCH_SIZE)
        print(f"start {i}")
        # create prompts with fixed appended text
        prompts = [
            items[j]
            + " Displayed against a white background, ensuring the entire item is visible and centrally placed. No one wears it."
            for j in range(i, last)
        ]
        numbers = list(range(i, last))
        filename = f"basic_{args.image_id}"

        # generate images
        images = pipe.gen_img(
            prompts,
            width=WIDTH,
            height=HEIGHT,
            num_inference_steps=INFERENCE_STEP,
            return_dict=True,
        )[0]

        # save images to disk
        os.makedirs(os.path.join(gen_img_save_path, filename), exist_ok=True)
        for num, img in zip(numbers, images):
            os.makedirs(os.path.join(gen_img_save_path, filename), exist_ok=True)
            img.save(os.path.join(gen_img_save_path, filename, f"query_{num}.jpg"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # GPU number argument (default 0)
    parser.add_argument(
        "-n",
        "--number_gpu",
        dest="number_gpu",
        action="store",
        required=False,
        default="0",
    )
    # image ID argument (default 0)
    parser.add_argument(
        "-i", "--image_id", dest="image_id", action="store", required=False, default=0
    )
    args = parser.parse_args()

    # create output directories if not exist
    os.makedirs(gen_img_save_path, exist_ok=True)
    os.makedirs(gen_embed_save_path, exist_ok=True)

    main(args)
