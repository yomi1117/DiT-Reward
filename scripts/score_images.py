"""Score image/prompt pairs with a released model, saving a reproducible receipt."""
import argparse
import json
from pathlib import Path
import torch
from dit_reward.inference import DiTReward

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["medium", "large", "qwen"], required=True)
    parser.add_argument("--image", nargs="+", required=True)
    parser.add_argument("--prompt", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--revision", help="Pinned Hugging Face commit, recommended")
    parser.add_argument("--backbone", help="Local SD3.5 base directory, optional")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        parser.error("Refusing to overwrite an existing score receipt")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    repo = {"medium":"iclr2027-7366/DiT-Reward-SD35-Medium",
            "large":"iclr2027-7366/DiT-Reward-SD35-Large",
            "qwen":"iclr2027-7366/DiT-Reward-Qwen-Image"}[args.model]
    scorer = DiTReward.from_pretrained(repo, revision=args.revision,
        backbone_path=args.backbone, device=args.device, verify_hashes=True)
    scores = scorer.score(args.image, args.prompt, batch_size=args.batch_size)
    receipt = {"repository":repo, "revision":args.revision, "seed":args.seed,
        "batch_size":args.batch_size, "scores":scores, "config":scorer.config}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
    print(json.dumps({"scores":scores, "output":str(path)}, allow_nan=False))
