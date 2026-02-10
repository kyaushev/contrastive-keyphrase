import argparse
import os
import torch

from transformers import set_seed as hf_set_seed
from src.arguments import get_inference_args
from src.inferencing import GeneratorInference, RankerInference
from src.logger import FileLogger
from src.utils import set_seed as util_set_seed  # Use our own set_seed for consistency


def main(args: argparse.Namespace) -> None:
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Sanitize model name for log/path from full path potentially
    model_name_log_part = os.path.basename(str(args.model_name_or_path).rstrip(" /\\"))

    # Construct a more specific log experiment name
    ops_parts = []
    if args.do_extract:
        ops_parts.append("extract")
    if args.do_generate:
        ops_parts.append("generate")
    if args.do_generate_abs_candidates:
        ops_parts.append("gen_cands")
    if args.do_rank:
        ops_parts.append("rank")
    ops_str = "_".join(ops_parts) if ops_parts else "no_ops"

    log_experiment_name = f"inference_{args.stage}_{model_name_log_part}_{args.dataset_name}_{args.split}_{ops_str}"
    logger = FileLogger(log_experiment_name).get_logger()  # Logger init

    logger.info(
        f"Starting inference on device: {args.device} for stage: {args.stage}, split: {args.split}"
    )

    # Set seed using our utility and Hugging Face's
    util_set_seed(args.seed)  # Sets Python, NumPy, PyTorch seeds
    hf_set_seed(args.seed)  # Sets Hugging Face specific seeds if any additional
    logger.info(f"Random seed set to: {args.seed}")

    try:
        logger.info(
            "Effective Inference Configuration:\n%s",
            "\n".join(f"  {k:<30}: {v}" for k, v in sorted(vars(args).items())),
        )

        if args.stage == "generation":
            if not (
                args.do_extract or args.do_generate or args.do_generate_abs_candidates
            ):
                logger.warning(
                    "Generation stage selected, but no specific operation (extract, generate, gen_cands) enabled. Exiting."
                )
                return
            processor = GeneratorInference(args)
            _run_generator_ops(processor, args)
        elif args.stage == "ranking":
            if not args.do_rank:
                logger.warning(
                    "Ranking stage selected, but --do_rank not specified. Exiting."
                )
                return
            if (
                not args.prev_model and args.do_rank
            ):  # prev_model is crucial for RankerDataset
                logger.error(
                    "For 'ranking' stage with 'do_rank', '--prev_model' (generator model ID/path) "
                    "is required by RankerDataset to locate candidate files. Aborting."
                )
                raise ValueError("--prev_model is required for ranking stage.")
            processor = RankerInference(args)
            _run_ranker_ops(processor, args)
        else:
            # This case should be caught by argparse choices, but as a safeguard:
            raise ValueError(
                f"Invalid stage: {args.stage}. Must be 'generation' or 'ranking'."
            )

        logger.info(
            f"--- {args.stage.capitalize()} Inference Operations Finished Successfully ---"
        )
    except Exception as exc:
        logger.error(
            f"{args.stage.capitalize()} inference failed: {str(exc)}", exc_info=True
        )
        # Consider re-raising or exiting with error code for script automation
        raise SystemExit(f"Inference failed: {str(exc)}")


def _run_generator_ops(processor: GeneratorInference, args: argparse.Namespace) -> None:
    logger = FileLogger.get_logger()  # Get existing logger instance
    logger.info(f"--- Running Generator Operations for split: {processor.split} ---")
    if args.do_extract:
        logger.info("Executing present keyphrase extraction...")
        processor.extract()
    if args.do_generate:
        logger.info("Executing absent keyphrase generation...")
        processor.generate()
    if args.do_generate_abs_candidates:
        logger.info("Generating candidate absent keyphrases for ranking...")
        processor.generate_candidates()
    # No warning if no ops, main function checks this.


def _run_ranker_ops(processor: RankerInference, args: argparse.Namespace) -> None:
    logger = FileLogger.get_logger()  # Get existing logger instance
    logger.info(f"--- Running Ranker Operations for split: {processor.split} ---")
    if args.do_rank:  # Main function already checks if do_rank is true for this stage
        logger.info("Executing candidate ranking...")
        processor.rank()
    # No else needed due to check in main.


if __name__ == "__main__":
    parser = get_inference_args()
    cli_args = parser.parse_args()
    main(cli_args)
