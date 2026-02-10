import argparse
import torch

from src.arguments import get_shared_args
from src.datasets import GeneratorDataset, RankerDataset
from src.logger import FileLogger
from src.modelling import TokenizerLoader


def main(args: argparse.Namespace) -> None:
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log_experiment_name = f"cache_{args.stage}_{args.dataset_name}"
    logger = FileLogger(log_experiment_name).get_logger()
    logger.info(
        f"Starting dataset cache build on device: {args.device} for stage: {args.stage}"
    )

    logger.info(
        "Effective Cache Args:\n%s",
        "\n".join(f"  {k:<30}: {v}" for k, v in sorted(vars(args).items())),
    )

    tokenizer = TokenizerLoader(args).load_tokenizer()
    dataset_class = GeneratorDataset if args.stage == "generation" else RankerDataset

    for split in args.splits:
        logger.info(f"Caching split: {split}")
        dataset_class(args=args, tokenizer=tokenizer, split=split)

    logger.info("Dataset cache build completed.")


if __name__ == "__main__":
    parser = get_shared_args()
    parser.description = "Cache dataset splits without running training/inference"
    parser.add_argument(
        "--splits",
        type=str,
        default="train,valid,test",
        help="Comma-separated splits to cache (e.g., train,valid,test).",
    )
    # parser.add_argument(
    #     "--force_data_loader",
    #     action="store_true",
    #     help="Force recreate dataloader cache.",
    # )
    cli_args = parser.parse_args()
    cli_args.splits = [s.strip() for s in cli_args.splits.split(",") if s.strip()]
    main(cli_args)
