import argparse
import os
import time
import torch

from transformers import (
    TrainingArguments,
    set_seed as hf_set_seed,
    EarlyStoppingCallback,
)
from src.modelling import GeneratorModel, RankerModel, GeneratorConfig, RankerConfig
from src.training import CustomTrainer
from src.arguments import get_train_args
from src.logger import FileLogger
from src.datasets import GeneratorDataset, RankerDataset
from src.modelling import TokenizerLoader
from src.utils import set_seed as util_set_seed


def format_duration(seconds: float) -> str:
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds_rem = divmod(remainder, 60)
    parts = []
    if hours > 0:
        parts.append(f"{hours:02d}h")
    if minutes > 0 or hours > 0:
        parts.append(f"{minutes:02d}m")
    parts.append(f"{seconds_rem:02d}s")
    return " ".join(parts)


def get_cleaned_model_name(model_path_or_id: str) -> str:
    """
    Cleans the model name or path for use in logging and directory naming.
    If it's a checkpoint path like "stage_actual-model-name_dataset",
    it extracts "actual-model-name".
    If it's an HF ID like "org/actual-model-name", it extracts "actual-model-name".
    """
    name = os.path.basename(str(model_path_or_id).rstrip(" /\\"))
    common_datasets_for_suffix_check = ["mlsa", "math", "hist", "ling", "med"]

    # Check if it looks like one of our structured checkpoint names
    # e.g., "generation_ru-mbart-large-summ_mlsa" or "ranking_FRIDA_math"
    is_structured_checkpoint_name = (name.startswith("generation_") or name.startswith("ranking_")) and \
                                    "_" in name[name.find("_") + 1:]

    if os.path.isdir(model_path_or_id) or is_structured_checkpoint_name:
        # It's a directory or a name that matches the checkpoint structure
        parts = name.split('_', 1)  # Split off stage prefix like "generation_"
        if len(parts) > 1:
            name_after_stage = parts[1]  # e.g., "ru-mbart-large-summ_mlsa" or "FRIDA_math" or "ru-mbart-large-summ"

            # Try to split off a dataset suffix
            name_parts_suffix_check = name_after_stage.rsplit('_', 1)
            if len(name_parts_suffix_check) > 1:  # Potential base_name and suffix
                base_candidate = name_parts_suffix_check[0]
                suffix_candidate = name_parts_suffix_check[1]
                if suffix_candidate in common_datasets_for_suffix_check and base_candidate:
                    return base_candidate  # Successfully stripped known dataset suffix
                else:
                    # Suffix wasn't a known dataset, or no base name was left, so assume it's part of the model name
                    return name_after_stage
            else:  # No underscore found by rsplit, so no dataset suffix to strip
                return name_after_stage
        else:  # No stage prefix found, should not happen if is_structured_checkpoint_name was true
            # or if it's a directory with a simple name. Return the basename.
            return name
    else:
        # If it's an HF ID (e.g., "d0rj/ru-mbart-large-summ") or a simple name not matching checkpoint structure
        return name


def main(args: argparse.Namespace) -> None:
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cleaned_model_name_for_paths = get_cleaned_model_name(args.model_name_or_path)

    log_experiment_name = (
        f"train_{args.stage}_{cleaned_model_name_for_paths}_{args.dataset_name}"
    )
    logger = FileLogger(log_experiment_name).get_logger()
    logger.info(f"Starting training on device: {args.device} for stage: {args.stage}")
    logger.info(f"Model name for paths: {cleaned_model_name_for_paths}")

    util_set_seed(args.seed)
    hf_set_seed(args.seed)
    logger.info(f"Global random seed set to: {args.seed}")

    # Construct training output directory
    current_run_output_dir_name = (
        f"{args.stage}_{cleaned_model_name_for_paths}_{args.dataset_name}"
    )
    training_output_dir = os.path.join(
        args.train_output_dir, current_run_output_dir_name
    )
    logger.info(f"Hugging Face Trainer output directory: {training_output_dir}")

    metric_for_best = "f1_at_m"  # Custom metric key from _calculate_metrics_static

    training_args_hf = TrainingArguments(
        output_dir=training_output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.valid_batch_size,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_dir=os.path.join(
            training_output_dir, "hf_trainer_logs"
        ),  # HF Trainer specific logs
        logging_strategy="steps",
        logging_steps=500,
        # Log ~20 times per epoch, min 1
        eval_strategy="epoch" if args.run_validation else "no",
        save_strategy="epoch"
        if args.run_validation
        else "epoch",  # Save each epoch if no validation
        save_total_limit=2 if args.run_validation else 1,  # Keep best and last if validating, else just last
        load_best_model_at_end=args.run_validation,
        metric_for_best_model=metric_for_best if args.run_validation else None,
        greater_is_better=True if args.run_validation else None,
        learning_rate=args.lr,
        seed=args.seed,  # For Trainer's internal ops
        gradient_accumulation_steps=1,  # Default, can be changed
        max_grad_norm=args.max_grad_norm,
        report_to=["tensorboard"],  # Or wandb, etc.
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,  # Good with CUDA
        dataloader_drop_last=False,  # Usually False for eval, can be True for train for speed
    )
    logger.info(
        "Effective Training Arguments (CLI):\n%s",
        "\n".join(f"  {k:<30}: {v}" for k, v in sorted(vars(args).items())),
    )
    logger.info(
        "Effective Training Arguments (HuggingFace):\n%s",
        training_args_hf.to_json_string(),
    )

    tokenizer_path_for_current_task = args.model_name_or_path
    logger.info(f"Loading tokenizer for current task from: {tokenizer_path_for_current_task}")
    current_task_tokenizer_args = argparse.Namespace(**vars(args))
    current_task_tokenizer_args.tokenizer_name_or_path = tokenizer_path_for_current_task

    tokenizer = TokenizerLoader(current_task_tokenizer_args).load_tokenizer()

    dataset_class = GeneratorDataset if args.stage == "generation" else RankerDataset
    train_dataset = dataset_class(args=args, tokenizer=tokenizer, split="train")
    eval_dataset = (
        dataset_class(args=args, tokenizer=tokenizer, split="valid")
        if args.run_validation
        else None
    )
    data_collator = train_dataset.collate_fn

    config_class = GeneratorConfig if args.stage == "generation" else RankerConfig
    model_class = GeneratorModel if args.stage == "generation" else RankerModel

    model_load_path = args.model_name_or_path

    cli_param_overrides = {  # Parameters from CLI to override checkpoint's config for the NEW run
        "nt_xent_temperature": args.nt_xent_temperature,
        "theta": args.theta,
    }
    if args.stage == "generation":
        cli_param_overrides["gamma"] = args.gamma
        cli_param_overrides["custom_sep_token"] = args.custom_sep_token
        cli_param_overrides["custom_bos_token"] = args.custom_bos_token
        cli_param_overrides["extraction_top_k"] = args.extraction_top_k
    else:  # ranking
        cli_param_overrides["ranker_top_k"] = args.ranker_top_k

    # custom_config_params = {
    #     "nt_xent_temperature": args.nt_xent_temperature,
    #     "pad_token_id": tokenizer.pad_token_id,
    #     "eos_token_id": tokenizer.eos_token_id,
    #     "bos_token_id": tokenizer.bos_token_id,  # Architectural BOS from tokenizer
    #     # "vocab_size": len(tokenizer),
    #     "theta": args.theta,  # Initial theta, will be updated by trainer if validated
    # }
    #
    # if args.stage == "generation":
    #     custom_config_params["gamma"] = args.gamma
    #     custom_config_params["custom_sep_token"] = args.custom_sep_token  # Store string
    #     custom_config_params["custom_bos_token"] = args.custom_bos_token  # Store string
    #     custom_config_params["extraction_top_k"] = args.extraction_top_k
    # else:  # ranking
    #     custom_config_params["ranker_top_k"] = args.ranker_top_k

    if os.path.isdir(model_load_path):
        logger.info(
            f"Attempting to load custom model directly from checkpoint: {model_load_path}"
        )
        # Let from_pretrained load the config from the checkpoint path first.
        # It will also load the state_dict.
        # The tokenizer passed here is the NEW task's tokenizer. This is for the
        # GeneratorModel's _tokenizer_ref if it needs it during/after loading.
        # The primary concern for vocab size matching during state_dict load
        # is the config that from_pretrained internally loads from model_load_path.
        try:
            model = model_class.from_pretrained(
                pretrained_model_name_or_path=model_load_path,
                local_files_only=True,
                # tokenizer=tokenizer,  # Pass current task's tokenizer for model's internal ref
                # ignore_mismatched_sizes=True # Try False first for strictness
            )
            logger.info(f"Model loaded from checkpoint. Initial model.config.vocab_size: {model.config.vocab_size}, "
                        f"Actual embedding size: {model.get_input_embeddings().weight.shape[0]}")

            # After loading, model.config should reflect the checkpoint's original config.
            # Now, apply CLI overrides for the new finetuning run.
            # DO NOT override model.config.vocab_size or model.config.base_model_name_or_path here with CLI values.
            for k, v_cli in cli_param_overrides.items():
                if hasattr(model.config, k):
                    v_checkpoint = getattr(model.config, k)
                    if v_checkpoint != v_cli:
                        logger.info(
                            f"Overriding model.config param '{k}' from checkpoint value '{v_checkpoint}' to CLI value '{v_cli}'."
                        )
                        setattr(model.config, k, v_cli)
                else:
                    logger.info(f"Adding CLI param '{k}' with value '{v_cli}' to model.config.")
                    setattr(model.config, k, v_cli)

            # Ensure special token IDs from the NEW tokenizer are in the model's config if they are going to be used by the model directly
            # (though usually the tokenizer handles this during encoding).
            # This is more for consistency if the model's generate() or other methods directly use config.pad_token_id etc.
            model.config.pad_token_id = tokenizer.pad_token_id
            model.config.eos_token_id = tokenizer.eos_token_id
            model.config.bos_token_id = tokenizer.bos_token_id
            # For Generator, decoder_start_token_id is also important
            if hasattr(model.config, 'decoder_start_token_id'):
                # Try to preserve from model if possible, else use tokenizer's BOS
                model.config.decoder_start_token_id = model.config.decoder_start_token_id or tokenizer.bos_token_id or model.config.bos_token_id


        except RuntimeError as e:
            logger.error(f"RuntimeError during model_class.from_pretrained: {e}", exc_info=True)
            if "size mismatch for final_logits_bias" in str(e):
                logger.error(
                    "Size mismatch error encountered. This often means the vocab_size in the "
                    "checkpoint's config.json does not match the actual weights in pytorch_model.bin, "
                    "or the new tokenizer has a different size and the model needs resizing AFTER initial load attempt "
                    "with ignore_mismatched_sizes=True."
                )
                logger.info("Attempting to load with ignore_mismatched_sizes=True...")
                # This will load weights that match in shape and re-initialize those that don't (like lm_head).
                model = model_class.from_pretrained(
                    pretrained_model_name_or_path=model_load_path,
                    local_files_only=True,
                    tokenizer=tokenizer,
                    ignore_mismatched_sizes=True  # Allow loading parts of the model
                )
                logger.info("Model loaded with ignore_mismatched_sizes=True. "
                            f"Initial model.config.vocab_size: {model.config.vocab_size}, "
                            f"Actual embedding size: {model.get_input_embeddings().weight.shape[0]}")
                # Apply CLI overrides again
                for k, v_cli in cli_param_overrides.items():  # Apply overrides
                    if hasattr(model.config, k) and getattr(model.config, k) != v_cli:
                        setattr(model.config, k, v_cli)
                    elif not hasattr(model.config, k):
                        setattr(model.config, k, v_cli)
                model.config.pad_token_id = tokenizer.pad_token_id
                model.config.eos_token_id = tokenizer.eos_token_id
                model.config.bos_token_id = tokenizer.bos_token_id
                if hasattr(model.config, 'decoder_start_token_id'):
                    model.config.decoder_start_token_id = model.config.decoder_start_token_id or tokenizer.bos_token_id or model.config.bos_token_id


            else:
                raise e  # Re-raise other RuntimeErrors
        logger.info(
            f"Model successfully instantiated/loaded from checkpoint. Effective model.config.vocab_size before resize: {model.config.vocab_size}")

    else:  # Training from scratch using an HF Hub ID
        logger.info(f"Initializing new model using base HuggingFace model: {model_load_path}")
        # Vocab size for new model's config will be from the current task's tokenizer
        config_for_new_model = config_class(
            base_model_name_or_path=model_load_path,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
            vocab_size=len(tokenizer),  # Key: use current tokenizer's length
            **cli_param_overrides
        )
        if hasattr(config_for_new_model, 'decoder_start_token_id'):  # Ensure decoder_start_token_id is set
            config_for_new_model.decoder_start_token_id = config_for_new_model.decoder_start_token_id or tokenizer.bos_token_id or config_for_new_model.bos_token_id

        model = model_class(config_for_new_model, tokenizer=tokenizer)
        logger.info(f"New model initialized. Vocab size: {model.config.vocab_size}")

    # Move model to target device BEFORE any resizing
    model.to(args.device)
    logger.info(f"Model moved to device: {args.device}")

    # Ensure embeddings match tokenizer, critical after loading/initializing
    current_model_vocab_size = model.get_input_embeddings().weight.shape[0]
    target_tokenizer_vocab_size = len(tokenizer)

    if current_model_vocab_size != target_tokenizer_vocab_size:
        logger.info(
            f"Resizing model token embeddings. Current: {current_model_vocab_size}, Target (tokenizer): {target_tokenizer_vocab_size}."
        )
        model.resize_token_embeddings(target_tokenizer_vocab_size)
        current_bias = model.final_logits_bias
        new_bias = torch.zeros(1, len(tokenizer), device=current_bias.device)
        new_bias[:, :current_bias.shape[1]] = current_bias.data  # Copy old values
        model.final_logits_bias = torch.nn.Parameter(new_bias)  # Update buffer
        model.config.vocab_size = len(tokenizer)

        # Verify resize and update config
        final_model_vocab_size = model.get_input_embeddings().weight.shape[0]
        if final_model_vocab_size != target_tokenizer_vocab_size:
            logger.error(
                f"CRITICAL: Model embedding vocab_size ({final_model_vocab_size}) "
                f"still differs from target tokenizer ({target_tokenizer_vocab_size}) after resize. "
            )
        model.config.vocab_size = final_model_vocab_size  # Ensure config reflects reality for saving
        logger.info(f"Model embeddings resized. New vocab size: {model.config.vocab_size}")
    else:
        logger.info(
            f"Model vocab size ({current_model_vocab_size}) already matches tokenizer vocab size ({target_tokenizer_vocab_size}). No resize needed.")
        model.config.vocab_size = current_model_vocab_size


    callbacks = []
    if args.run_validation and args.max_tolerance > 0:  # Use HF early stopping
        callbacks.append(
            EarlyStoppingCallback(early_stopping_patience=args.max_tolerance)
        )

    trainer = CustomTrainer(
        model=model,
        args=training_args_hf,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if training_args_hf.do_eval else None,
        tokenizer=tokenizer,  # Passed for saving, and potentially if model needs it internally
        data_collator=data_collator,
        compute_metrics=CustomTrainer.compute_metrics if args.run_validation else None,
        callbacks=callbacks if callbacks else None,
    )

    start_time = time.time()
    logger.info(f"--- Starting {args.stage.capitalize()} Training ---")

    resume_from_checkpoint_path = None
    if args.resume_train:
        # HF Trainer handles finding the latest checkpoint in output_dir if True, or specific path
        resume_from_checkpoint_path = True  # Auto-resume from training_output_dir
        logger.info(
            f"Attempting to resume training from checkpoints in: {training_output_dir}"
        )

    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint_path)
    trainer.save_model()  # Saves final model (best if load_best_model_at_end, else last)
    trainer.save_state()  # Saves optimizer, scheduler, RNG states
    duration = time.time() - start_time
    logger.info(f"--- {args.stage.capitalize()} Training Completed Successfully ---")
    logger.info(f"Total training duration: {format_duration(duration)}")
    if hasattr(train_result, "metrics") and train_result.metrics:
        logger.info(f"Final Train metrics: {train_result.metrics}")

    # Final check of saved config
    try:
        final_saved_config = config_class.from_pretrained(training_output_dir)
        logger.info(
            f"Theta from final saved config in {training_output_dir}: {final_saved_config.theta:.4f}"
        )
    except Exception as e:
        logger.error(
            f"Could not reload and verify final model config from {training_output_dir}: {e}"
        )


if __name__ == "__main__":
    parser = get_train_args()  # Get the combined parser
    cli_args = parser.parse_args()
    main(cli_args)
