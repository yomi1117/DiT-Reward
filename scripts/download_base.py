"""Download a licensed base model to a user-chosen directory for training."""
import argparse
from huggingface_hub import snapshot_download

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["medium", "large", "qwen"], required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    repo = {"medium":"stabilityai/stable-diffusion-3.5-medium",
            "large":"stabilityai/stable-diffusion-3.5-large", "qwen":"Qwen/Qwen-Image"}[args.model]
    snapshot_download(repo, local_dir=args.output)
