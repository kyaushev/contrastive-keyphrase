import argparse
from typing import Optional


def get_shared_args(
    parent_parser: Optional[argparse.ArgumentParser] = None,
) -> argparse.ArgumentParser:
    """Creates and returns the base argument parser with shared arguments across all stages.

    Args:
        parent_parser: Optional parent parser to inherit from.

    Returns:
        argparse.ArgumentParser: Base parser with shared configuration arguments.
    """
    parser = argparse.ArgumentParser(
        parents=[parent_parser] if parent_parser else [],
        add_help=True,
        description="Shared configuration arguments for all pipeline stages",
    )
    # Model configuration group
    model_group = parser.add_argument_group("Model Configuration")
    model_group.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["generation", "ranking"],
        help="Pipeline stage to execute (required).",
    )
    model_group.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="HuggingFace Hub identifier for base model, or path to a previously trained custom model (required).",
    )
    model_group.add_argument(
        "--tokenizer_name_or_path",
        type=str,
        help="Path to pretrained tokenizer or HuggingFace Hub identifier. Defaults to model_name_or_path if not set.",
    )
    model_group.add_argument(
        "--train_output_dir",
        type=str,
        default="checkpoints/",
        help="Root output directory for training. HF Trainer will create subdirectories here.",
    )
    model_group.add_argument(
        "--max_seq_length",
        type=int,
        default=256,
        help="Maximum input sequence length after tokenization.",
    )
    model_group.add_argument(
        "--custom_sep_token",
        type=str,
        default="<sep>",
        help="Custom separator token for formatting multiple phrases in targets/outputs (Generator).",
    )
    model_group.add_argument(
        "--custom_bos_token",
        type=str,
        default="<s>",  # This is a string prefix, not necessarily model's architectural BOS.
        help="Custom beginning-of-sequence string prefix, e.g., for language tags or task prompts (Generator source).",
    )
    model_group.add_argument(
        "--prev_model",
        type=str,
        default=None,
        help="Path to a previously trained model checkpoint to load initial weights from (for new training runs), or generator model ID for RankerDataset.",
    )
    model_group.add_argument(
        "--prev_dataset_name",
        type=str,
        default=None,  # Primarily for RankerDataset if candidates come from a model trained on a different dataset.
        help="Dataset name associated with the prev_model's candidates (used by RankerDataset if candidates are from a different dataset context). Defaults to current dataset_name if not provided.",
    )
    model_group.add_argument(
        "--theta",
        type=float,
        default=0.5,
        help="Initial threshold for candidate selection (extraction/ranking). Can be optimized during training.",
    )
    model_group.add_argument(
        "--ranker_prefix",
        type=str,
        default="",
        help="Prefix for T5/encoder inputs in RankerModel (e.g., 'categorize: ').",
    )
    model_group.add_argument(
        "--extraction_top_k",
        type=int,
        default=5,
        help="Top-k candidates to select during extraction phase of GeneratorModel, after thresholding.",
    )
    model_group.add_argument(
        "--ranker_top_k",
        type=int,
        default=10,
        help="Top-k candidates to select during ranking by RankerModel (after thresholding).",
    )

    # Data configuration group
    data_group = parser.add_argument_group("Data Configuration")
    data_group.add_argument(
        "--dataset_name",
        type=str,
        required=True,
        help="Name of target dataset (required).",
    )
    data_group.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Base directory containing dataset files (e.g., where 'mlsa/' and 'math/' sub dirs reside) (required).",
    )
    data_group.add_argument(
        "--loader_cache_dir",
        type=str,
        required=True,
        help="Cache directory for dataloader outputs (required).",
    )
    data_group.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of subprocesses for data loading (passed to HF Trainer/DataLoader).",
    )
    data_group.add_argument(
        "--force_data_loader",
        action="store_true",
        help="Force recreate dataloader flag.",
    )
    data_group.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )

    return parser


def get_train_args(
    parser_to_update: Optional[argparse.ArgumentParser] = None,
) -> argparse.ArgumentParser:
    """Adds training-specific arguments to an argument parser setup.

    This function first ensures shared arguments are defined (using `get_shared_args`).
    If `parser_to_update` is provided, it is passed as `parent_parser` to
    `get_shared_args`, meaning the parser for shared arguments will inherit from it.
    Then, training-specific arguments are added to this parser (which now contains
    or inherits shared arguments).

    Args:
        parser_to_update: Optional. An `ArgumentParser` to serve as a parent
                          for the parser that defines shared arguments. If `None`,
                          the shared arguments parser is created without a parent.

    Returns:
        argparse.ArgumentParser: An `ArgumentParser` instance configured with
                                 both shared and training-specific arguments.
    """
    parser = get_shared_args(parent_parser=parser_to_update)
    parser.description = "Training configuration arguments for HuggingFace Trainer"

    # Training parameters group (many will be mapped to TrainingArguments)
    train_group = parser.add_argument_group(
        "Training Parameters (for HF TrainingArguments & Custom Model Config)"
    )
    train_group.add_argument(
        "--train_batch_size",
        type=int,
        default=16,
        help="Batch size for training data (per_device_train_batch_size).",
    )
    train_group.add_argument(
        "--valid_batch_size",
        type=int,
        default=40,
        help="Batch size for evaluation data (per_device_eval_batch_size).",
    )
    train_group.add_argument(
        "--lr", type=float, default=5e-5, help="Initial learning rate (learning_rate)."
    )
    train_group.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,  # Default 1.0 is common
        help="Maximum gradient norm for clipping (max_grad_norm). 0 to disable.",
    )
    train_group.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.0,
        help="Warmup proportion of total training steps (warmup_ratio).",
    )
    train_group.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Total number of training epochs (num_train_epochs).",
    )
    train_group.add_argument(
        "--max_tolerance",
        type=int,
        default=10,  # For custom early stopping if HF's not used
        help="Early stopping patience in epochs (if using custom logic, HF uses EarlyStoppingCallback).",
    )
    train_group.add_argument(
        "--resume_train",
        action="store_true",  # Becomes resume_from_checkpoint path/bool for Trainer
        help="Resume training from last checkpoint of the current run.",
    )
    train_group.add_argument(
        "--run_validation",
        action="store_true",  # Controls evaluation_strategy
        help="Enable validation during training.",
    )
    train_group.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help="Weight decay for AdamW optimizer (weight_decay).",
    )

    # Loss parameters group (for custom model configs)
    loss_group = parser.add_argument_group("Loss Parameters (for Custom Model Config)")
    loss_group.add_argument(
        "--nt_xent_temperature",
        type=float,
        default=0.1,
        help="Temperature for NT-Xent contrastive loss.",
    )
    loss_group.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Scaling factor for extraction loss component in GeneratorModel.",
    )
    return parser


def get_inference_args(
    parser_to_update: Optional[argparse.ArgumentParser] = None,
) -> argparse.ArgumentParser:
    """Adds inference-specific arguments to an argument parser setup.

    This function first ensures shared arguments are defined (using `get_shared_args`).
    If `parser_to_update` is provided, it is passed as `parent_parser` to
    `get_shared_args`, meaning the parser for shared arguments will inherit from it.
    Then, inference-specific arguments are added to this parser (which now contains
    or inherits shared arguments).

    Args:
        parser_to_update: Optional. An `ArgumentParser` to serve as a parent
                          for the parser that defines shared arguments. If `None`,
                          the shared arguments parser is created without a parent.

    Returns:
        argparse.ArgumentParser: An `ArgumentParser` instance configured with
                                 both shared and inference-specific arguments.
    """
    parser = get_shared_args(parent_parser=parser_to_update)
    parser.description = "Prediction configuration arguments"

    # Prediction parameters group
    pred_group = parser.add_argument_group("Prediction Parameters")
    pred_group.add_argument(
        "--train_batch_size",
        type=int,
        default=8,
        help="Batch size for processing 'train' split data during inference.",
    )
    pred_group.add_argument(
        "--valid_batch_size",
        type=int,
        default=40,
        help="Batch size for processing 'valid' split data during inference.",
    )
    pred_group.add_argument(
        "--test_batch_size",
        type=int,
        default=8,
        help="Batch size for processing 'test' split data during inference.",
    )
    pred_group.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "valid", "test"],
        help="Data split for inference (train, valid, test).",
    )

    # Generation-specific parameters
    gen_params_group = parser.add_argument_group(
        "Generation Specific Parameters (for GeneratorModel)"
    )
    gen_params_group.add_argument(
        "--num_return_sequences",
        type=int,
        default=50,
        help="Number of generated sequences per input (for candidate generation).",
    )
    gen_params_group.add_argument(
        "--num_beam_groups",
        type=int,
        default=1,
        help="Number of groups for diverse beam search.",
    )
    gen_params_group.add_argument(
        "--diversity_penalty",
        type=float,
        default=0.0,
        help="Diversity penalty for diverse beam search.",
    )
    gen_params_group.add_argument(
        "--top_k",
        type=int,
        default=0,  # Sampling param for generation
        help="Top-k sampling parameter for generation (0=disabled).",
    )
    gen_params_group.add_argument(
        "--top_p",
        type=float,
        default=0.95,
        help="Top-p (nucleus) sampling parameter for generation.",
    )
    gen_params_group.add_argument(
        "--beam_size", type=int, default=50, help="Number of beams for beam search."
    )
    gen_params_group.add_argument(
        "--max_new_tokens",
        type=int,
        default=100,
        help="Maximum number of new tokens to generate.",
    )
    gen_params_group.add_argument(
        "--max_candidate_gen_length",
        type=int,
        default=50,
        help="Maximum length of tokens for generated candidates (for Ranker input).",
    )
    gen_params_group.add_argument(
        "--no_repeat_ngram_size",
        type=int,
        default=2,
        help="Size of n-gram that cannot be repeated in generated text.",
    )

    # Prediction modes group
    mode_group = parser.add_argument_group("Prediction Modes")
    mode_group.add_argument(
        "--do_extract",
        action="store_true",
        help="Enable present keyphrase extraction mode (GeneratorModel).",
    )
    mode_group.add_argument(
        "--do_rank",
        action="store_true",
        help="Enable candidate ranking mode (RankerModel).",
    )
    mode_group.add_argument(
        "--do_generate",
        action="store_true",
        help="Enable absent keyphrase generation mode (GeneratorModel).",
    )
    mode_group.add_argument(
        "--do_generate_abs_candidates",
        action="store_true",
        help="Enable abstractive candidate generation for Ranker (GeneratorModel).",
    )
    return parser
