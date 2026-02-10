import argparse
import os
from typing import Tuple, List, Optional, Dict, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    PreTrainedModel,
    PretrainedConfig,
    PreTrainedTokenizerFast,
    AutoTokenizer,
    AutoModel,
    AutoModelForSeq2SeqLM,
    AutoConfig,
)

from src.logger import FileLogger
from src.losses import NTXentLoss
from src.utils import pad_tensors, compute_contrastive_scores, select_candidates_indices
from safetensors.torch import load_file as load_safetensors_file


class GeneratorConfig(PretrainedConfig):
    """
    Configuration class for the GeneratorModel.

    Inherits from `PretrainedConfig` and defines model-specific hyperparameters.

    Args:
        base_model_name_or_path (str): Identifier for the base HuggingFace model (e.g., "t5-small").
        nt_xent_temperature (float): Temperature for the NT-Xent contrastive loss.
        gamma (float): Weight for the extraction loss component.
        custom_sep_token (str): String literal for the custom separator token used in formatting targets.
        custom_bos_token (str): String literal for a custom beginning-of-sequence prefix, used for source text.
                                 This is not necessarily the model's architectural BOS token.
        extraction_top_k (int): Top-k candidates to select during the extraction phase after thresholding.
        theta (float): Initial threshold for candidate selection (extraction/ranking).
        pad_token_id (Optional[int]): ID of the padding token. Set from tokenizer during model initialization if None.
        eos_token_id (Optional[int]): ID of the end-of-sequence token. Set from tokenizer if None.
        bos_token_id (Optional[int]): ID of the model's architectural beginning-of-sequence token. Set from tokenizer if None.
        d_model (Optional[int]): Dimensionality of the model. Derived from the base model if None.
        vocab_size (Optional[int]): Size of the vocabulary. Derived from the base model/tokenizer if None.
        is_encoder_decoder (bool): Whether the model is an encoder-decoder architecture. Defaults to True.
        **kwargs: Additional keyword arguments passed to the `PretrainedConfig` superclass.
    """

    model_type = "custom_generator"

    def __init__(
        self,
        base_model_name_or_path: str = "t5-small",
        nt_xent_temperature: float = 0.1,  # For NTXentLoss
        gamma: float = 1.0,  # Weight for extraction loss
        custom_sep_token: str = "<sep>",  # String literal for target formatting
        custom_bos_token: str = "<s>",  # String literal for source prefix (NOT architectural BOS)
        extraction_top_k: int = 5,
        theta: float = 0.5,
        # Architectural token IDs (will be set from tokenizer during model init)
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        bos_token_id: Optional[
            int
        ] = None,  # Actual model BOS (e.g., tokenizer.bos_token_id)
        d_model: Optional[int] = None,
        vocab_size: Optional[int] = None,
        is_encoder_decoder: bool = True,
        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
            **kwargs,
        )
        self.base_model_name_or_path = base_model_name_or_path
        self.nt_xent_temperature = nt_xent_temperature
        self.gamma = gamma
        self.custom_sep_token = custom_sep_token
        self.custom_bos_token = custom_bos_token
        self.extraction_top_k = extraction_top_k
        self.theta = theta
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.is_encoder_decoder = is_encoder_decoder


class RankerConfig(PretrainedConfig):
    """
    Configuration class for the RankerModel.

    Inherits from `PretrainedConfig` and defines model-specific hyperparameters.

    Args:
        base_model_name_or_path (str): Identifier for the base HuggingFace model (e.g., "bert-base-uncased").
        nt_xent_temperature (float): Temperature for the NT-Xent contrastive loss.
        ranker_top_k (int): Top-k candidates to select during ranking after thresholding.
        theta (float): Initial threshold for candidate selection (ranking).
        pad_token_id (Optional[int]): ID of the padding token. Set from tokenizer during model initialization if None.
        eos_token_id (Optional[int]): ID of the end-of-sequence token. Less common for encoders but can be part of vocab.
        bos_token_id (Optional[int]): ID of the model's architectural beginning-of-sequence token. Set from tokenizer if None.
        d_model (Optional[int]): Dimensionality of the model. Derived from the base model if None.
        vocab_size (Optional[int]): Size of the vocabulary. Derived from the base model/tokenizer if None.
        is_encoder_decoder (bool): Whether the model is an encoder-decoder architecture. Defaults to False for rankers.
        **kwargs: Additional keyword arguments passed to the `PretrainedConfig` superclass.
    """

    model_type = "custom_ranker"

    def __init__(
        self,
        base_model_name_or_path: str = "bert-base-uncased",
        nt_xent_temperature: float = 0.1,  # For NTXentLoss
        ranker_top_k: int = 10,
        theta: float = 0.5,
        # Architectural token IDs
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        bos_token_id: Optional[int] = None,  # Actual model BOS
        d_model: Optional[int] = None,
        vocab_size: Optional[int] = None,
        is_encoder_decoder: bool = False,
        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
            **kwargs,
        )
        self.base_model_name_or_path = base_model_name_or_path
        self.nt_xent_temperature = nt_xent_temperature
        self.ranker_top_k = ranker_top_k
        self.theta = theta
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.is_encoder_decoder = is_encoder_decoder


class GeneratorModel(PreTrainedModel):
    """
    A custom generator model that combines sequence-to-sequence generation
    with a keyphrase extraction mechanism.

    It wraps a base encoder-decoder model (e.g., T5, BART) and adds:
    1. A generation head (from the base model) for generating absent keyphrases.
    2. An extraction head that uses projected embeddings of the document and
       candidate keyphrases from the source text to compute contrastive scores.
       This head is trained with NT-Xent loss.

    The total loss is a weighted sum of the generation loss and the extraction loss.

    Args:
        config (GeneratorConfig): The configuration instance for this model.
        tokenizer (Optional[PreTrainedTokenizerFast]): The tokenizer associated with this model.
            Used to ensure consistency of vocabulary size and special token IDs.
    """

    config_class = GeneratorConfig
    base_model_prefix = "encoder_decoder_base_model"

    def __init__(
        self,
        config: GeneratorConfig,
        tokenizer: Optional[PreTrainedTokenizerFast] = None,
    ):
        super().__init__(config)
        self.logger = FileLogger.get_logger()
        self.logger.info(f"Initializing GeneratorModel. Main config (GeneratorConfig) passed: {self.config.to_dict()}")

        checkpoint_path_for_weights = self.config._name_or_path
        original_base_model_for_architecture = self.config.base_model_name_or_path

        self.logger.info(f"Path for loading weights (checkpoint): {checkpoint_path_for_weights}")
        self.logger.info(f"Original base model for architecture: {original_base_model_for_architecture}")

        try:
            base_architecture_config = AutoConfig.from_pretrained(
                original_base_model_for_architecture,
            )
            self.logger.info(
                f"Loaded base ARCHITECTURE config for: {original_base_model_for_architecture}. "
                f"Original vocab size in this arch config: {base_architecture_config.vocab_size}"
            )
        except Exception as e:
            self.logger.error(
                f"Failed to load base_architecture_config from {original_base_model_for_architecture}: {e}",
                exc_info=True)
            raise

        if not base_architecture_config.is_encoder_decoder:
            raise ValueError(
                f"Base model {original_base_model_for_architecture} for GeneratorModel must be an encoder-decoder."
            )
        self.config.is_encoder_decoder = True

        if hasattr(self.config, 'vocab_size') and self.config.vocab_size is not None:
            if base_architecture_config.vocab_size != self.config.vocab_size:
                self.logger.info(
                    f"Updating base_architecture_config.vocab_size (was {base_architecture_config.vocab_size}) "
                    f"to self.config.vocab_size ({self.config.vocab_size})."
                )
            base_architecture_config.vocab_size = self.config.vocab_size
        else:
            self.logger.warning(
                f"self.config.vocab_size is not set. Using vocab_size from base_architecture_config: "
                f"{base_architecture_config.vocab_size}. Updating self.config."
            )
            self.config.vocab_size = base_architecture_config.vocab_size  # Синхронизируем GeneratorConfig

        if self.config.d_model is not None:
            base_architecture_config.d_model = self.config.d_model
        else:
            self.config.d_model = base_architecture_config.d_model
        self.d_model = self.config.d_model

        if hasattr(self.config, 'decoder_start_token_id') and self.config.decoder_start_token_id is not None:
            base_architecture_config.decoder_start_token_id = self.config.decoder_start_token_id
        elif hasattr(base_architecture_config,
                     "decoder_start_token_id") and base_architecture_config.decoder_start_token_id is not None:
            self.config.decoder_start_token_id = base_architecture_config.decoder_start_token_id
        elif tokenizer and tokenizer.bos_token_id is not None:
            self.config.decoder_start_token_id = tokenizer.bos_token_id
            base_architecture_config.decoder_start_token_id = tokenizer.bos_token_id

        if self.config.pad_token_id is None and tokenizer: self.config.pad_token_id = tokenizer.pad_token_id
        if self.config.eos_token_id is None and tokenizer: self.config.eos_token_id = tokenizer.eos_token_id
        if self.config.bos_token_id is None and tokenizer: self.config.bos_token_id = tokenizer.bos_token_id

        self.logger.info(f"Instantiating base model '{original_base_model_for_architecture}' "
                         f"using weights from '{checkpoint_path_for_weights}' "
                         f"and modified architecture config (target vocab: {base_architecture_config.vocab_size})")

        self.encoder_decoder_base_model = AutoModelForSeq2SeqLM.from_pretrained(
            checkpoint_path_for_weights,
            config=base_architecture_config,
            ignore_mismatched_sizes=True
        )
        self.logger.info(
            f"Base model instantiated. Actual vocab size from base_model.config: "
            f"{self.encoder_decoder_base_model.config.vocab_size}. "
            f"Target self.config.vocab_size: {self.config.vocab_size}"
        )

        if self.encoder_decoder_base_model.config.tie_word_embeddings:
            self.encoder_decoder_base_model.tie_weights()
            self.logger.info("Called tie_weights() on base model in GeneratorModel __init__.")
            # shared_id = id(self.encoder_decoder_base_model.model.shared.weight)
            # lm_id = id(self.encoder_decoder_base_model.lm_head.weight)
            # self.logger.info(f"ID of shared: {shared_id}, ID of lm_head: {lm_id}")

        if self.encoder_decoder_base_model.config.vocab_size != self.config.vocab_size:
            self.logger.warning(
                f"Vocab size mismatch after base model instantiation! "
                f"Base model actual vocab: {self.encoder_decoder_base_model.config.vocab_size}, "
                f"Target self.config.vocab_size: {self.config.vocab_size}. "
                f"This can happen if `ignore_mismatched_sizes` was used and the checkpoint weights "
                f"implied a different size, or due to model-specific padding."
            )
            if self.encoder_decoder_base_model.config.vocab_size > self.config.vocab_size:
                self.logger.info(f"Updating self.config.vocab_size to match actual base model vocab: "
                                 f"{self.encoder_decoder_base_model.config.vocab_size}")
                self.config.vocab_size = self.encoder_decoder_base_model.config.vocab_size
            elif self.encoder_decoder_base_model.config.vocab_size < self.config.vocab_size:
                self.logger.warning(
                    f"Base model vocab ({self.encoder_decoder_base_model.config.vocab_size}) "
                    f"is SMALLER than self.config.vocab_size ({self.config.vocab_size}). "
                    f"This might indicate an issue with saved weights or config. Attempting to resize base model UP."
                )
                try:
                    self.encoder_decoder_base_model.resize_token_embeddings(self.config.vocab_size)
                    self.encoder_decoder_base_model.config.vocab_size = self.config.vocab_size  # Обновляем конфиг базовой модели
                    self.logger.info(
                        f"Base model resized UP in __init__. New base model vocab: {self.encoder_decoder_base_model.config.vocab_size}"
                    )
                except Exception as e_resize:
                    self.logger.error(f"FATAL: Resize UP in __init__ failed: {e_resize}", exc_info=True)
                    raise e_resize

        # "Dirty hack"
        if hasattr(self.encoder_decoder_base_model, "final_logits_bias") and \
                self.encoder_decoder_base_model.final_logits_bias is not None and \
                self.encoder_decoder_base_model.final_logits_bias.shape[-1] != self.config.vocab_size:
            self.logger.warning(
                f"Manually resizing final_logits_bias. Current shape: "
                f"{self.encoder_decoder_base_model.final_logits_bias.shape}, Target vocab: {self.config.vocab_size}"
            )
            current_bias = self.encoder_decoder_base_model.final_logits_bias
            new_bias = torch.zeros(1, self.config.vocab_size,
                                   device=current_bias.device, dtype=current_bias.dtype)
            copy_len = min(current_bias.shape[1], new_bias.shape[1])
            new_bias[:, :copy_len] = current_bias.data[:, :copy_len]
            self.encoder_decoder_base_model.final_logits_bias = nn.Parameter(new_bias)
            self.logger.info(f"final_logits_bias resized to {new_bias.shape}")

        self.config.vocab_size = self.encoder_decoder_base_model.config.vocab_size
        self.config.d_model = self.encoder_decoder_base_model.config.d_model
        if hasattr(self.encoder_decoder_base_model.config, 'decoder_start_token_id'):
            self.config.decoder_start_token_id = self.encoder_decoder_base_model.config.decoder_start_token_id

        self.doc_extractor = nn.Linear(self.d_model, self.d_model)
        self.kp_extractor = nn.Linear(self.d_model, self.d_model)

        nn.init.orthogonal_(self.doc_extractor.weight)
        if self.doc_extractor.bias is not None: nn.init.zeros_(self.doc_extractor.bias)
        nn.init.orthogonal_(self.kp_extractor.weight)
        if self.kp_extractor.bias is not None: nn.init.zeros_(self.kp_extractor.bias)

        self.loss_fct_ntxent = NTXentLoss(self.config.nt_xent_temperature, reduction="mean")
        self._tokenizer_ref = tokenizer

        self.logger.info(f"GeneratorModel initialization complete. Final self.config: {self.config.to_dict()}")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        # Step 1: Call the original from_pretrained method of the parent class (PreTrainedModel)
        # This will:
        #   - Load the model's configuration (cls.config_class).
        #   - Instantiate the model architecture using __init__(config).
        #   - Attempt to load weights from the checkpoint into the instantiated model,
        #     respecting cls.base_model_prefix for nested PreTrainedModel attributes.
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)

        # Step 2: Apply a manual fix for embedding and LM head weights if necessary.
        # This fix is intended for scenarios where the standard loading mechanism might not
        # perfectly handle tied weights
        # (e.g., shared embeddings saved as '...model.shared.weight' but lm_head or input_embeddings
        # are separate parameters in the instantiated base model object before this fix).

        # Determine the path to the weights file (.safetensors or .bin)
        checkpoint_file_path = None
        if os.path.isdir(pretrained_model_name_or_path):
            weights_file_st = os.path.join(pretrained_model_name_or_path, "model.safetensors")
            weights_file_bin = os.path.join(pretrained_model_name_or_path, "pytorch_model.bin")

            if os.path.exists(weights_file_st):
                checkpoint_file_path = weights_file_st
            elif os.path.exists(weights_file_bin):
                checkpoint_file_path = weights_file_bin
            else:
                model.logger.warning(
                    f"No weights file (.safetensors or .bin) found in directory {pretrained_model_name_or_path} "
                    f"for manual weight fix. Skipping fix."
                )
                return model  # Return the model as loaded by super()
        else:
            # If pretrained_model_name_or_path is a model ID from Hugging Face Hub,
            # the manual fix is typically not needed as Hub models are usually well-formed.
            # Also, we don't have direct access to the file_state_dict in the same way.
            model.logger.info(
                f"Loading from Hub ({pretrained_model_name_or_path}). Manual weight fix is not applied."
            )
            return model

        # Load the state_dict from the file again to access specific weights for the fix
        file_state_dict = None
        try:
            if checkpoint_file_path.endswith(".safetensors"):
                file_state_dict = load_safetensors_file(checkpoint_file_path, device="cpu")
            elif checkpoint_file_path.endswith(".bin"):
                file_state_dict = torch.load(checkpoint_file_path, map_location="cpu")
            else:  # Should not happen if path was determined correctly
                model.logger.warning(
                    f"Unsupported weights file format or SAFETENSORS_AVAILABLE is False for {checkpoint_file_path}")
                return model
        except Exception as e:
            model.logger.error(
                f"Failed to load state_dict from {checkpoint_file_path} for manual fix "
                f"within from_pretrained: {e}"
            )
            return model  # Return model as is if state_dict loading fails

        if not file_state_dict:
            model.logger.warning("File state_dict is empty. Skipping manual weight fix.")
            return model

        # --- Apply the fix for shared embeddings and LM head ---
        # Define the key for the shared weights as it's expected to be in the checkpoint file
        shared_weights_key_in_file = model.base_model_prefix + ".model.shared.weight"
        base_model_instance = model.encoder_decoder_base_model  # The nested Seq2Seq model

        if shared_weights_key_in_file in file_state_dict:
            shared_weights_from_file = file_state_dict[shared_weights_key_in_file].clone()
            model.logger.info(
                f"GeneratorModel.from_pretrained: Applying manual fix using weights from '{shared_weights_key_in_file}'."
            )

            current_device = base_model_instance.device  # Ensure tensors are on the correct device
            shared_weights_from_file = shared_weights_from_file.to(current_device)

            # Strategy:
            # 1. Try to update base_model_instance.model.shared.weight.
            # 2. If lm_head is not tied to model.shared.weight (different object ID), update lm_head separately.
            # 3. If model.shared.weight doesn't exist or shape mismatch, fall back to updating individual components.

            shared_updated_successfully = False
            if hasattr(base_model_instance.model, 'shared') and \
                    hasattr(base_model_instance.model.shared, 'weight') and \
                    base_model_instance.model.shared.weight.shape == shared_weights_from_file.shape:

                # Only update if values are actually different
                if not torch.allclose(base_model_instance.model.shared.weight.data, shared_weights_from_file):
                    base_model_instance.model.shared.weight.data = shared_weights_from_file
                    model.logger.info("  Updated base_model_instance.model.shared.weight.")
                    shared_updated_successfully = True
                else:
                    model.logger.info(
                        "  base_model_instance.model.shared.weight already matches file data. Skipping update.")
                    shared_updated_successfully = True  # Considered successful as it's already correct

            # If model.shared.weight was updated (or already correct), and lm_head is a *different* object,
            # it also needs to be updated from the shared_weights_from_file.
            if hasattr(base_model_instance, 'lm_head') and hasattr(base_model_instance.lm_head, 'weight'):
                # Check if lm_head is tied (same object as shared or input embeddings)
                is_lm_head_tied_to_shared = hasattr(base_model_instance.model, 'shared') and \
                                            hasattr(base_model_instance.model.shared, 'weight') and \
                                            id(base_model_instance.lm_head.weight) == id(
                    base_model_instance.model.shared.weight)

                if not is_lm_head_tied_to_shared:
                    model.logger.info(
                        "  lm_head.weight is not tied to model.shared.weight. Attempting separate update for lm_head.")
                    if base_model_instance.lm_head.weight.shape == shared_weights_from_file.shape:
                        if not torch.allclose(base_model_instance.lm_head.weight.data, shared_weights_from_file):
                            base_model_instance.lm_head.weight.data = shared_weights_from_file
                            model.logger.info("    Updated base_model_instance.lm_head.weight.")
                        else:
                            model.logger.info(
                                "    base_model_instance.lm_head.weight already matches file data for shared. Skipping update.")
                    else:
                        model.logger.warning(
                            f"    Shape mismatch for lm_head.weight: model has {base_model_instance.lm_head.weight.shape}, "
                            f"file's shared.weight has {shared_weights_from_file.shape}."
                        )
                elif shared_updated_successfully:  # lm_head IS tied and shared was updated
                    model.logger.info(
                        "  lm_head.weight is tied to model.shared.weight, should be updated via shared.weight.")

            # Fallback: If model.shared.weight wasn't found/updated, or if we need to be explicit
            if not shared_updated_successfully:
                model.logger.info(
                    "  model.shared.weight not found, shape mismatch, or update failed. "
                    "Attempting to update individual embedding/LM components."
                )
                components_to_update = [
                    ("model.encoder.embed_tokens", base_model_instance.get_input_embeddings()),
                    # Handles encoder typically
                    ("model.decoder.embed_tokens",
                     base_model_instance.get_output_embeddings() if base_model_instance.config.is_encoder_decoder else None),
                    # Handles decoder
                    ("lm_head",
                     base_model_instance.get_output_embeddings() if not base_model_instance.config.is_encoder_decoder else base_model_instance.lm_head)
                    # LM head itself
                ]
                # Remove duplicates if get_output_embeddings() and lm_head are the same object
                unique_components = {}
                for name, comp in components_to_update:
                    if comp is not None and hasattr(comp, 'weight'):
                        if id(comp.weight) not in unique_components:
                            unique_components[id(comp.weight)] = (name, comp)

                for name, component_attr in unique_components.values():
                    if component_attr.weight.shape == shared_weights_from_file.shape:
                        if not torch.allclose(component_attr.weight.data, shared_weights_from_file):
                            component_attr.weight.data = shared_weights_from_file
                            model.logger.info(f"    Updated weights for base_model.{name}.weight.")
                        else:
                            model.logger.info(f"    Weights for base_model.{name}.weight already match file data.")
                    else:
                        model.logger.warning(
                            f"    Shape mismatch for {name}.weight: model has {component_attr.weight.shape}, "
                            f"file's shared.weight has {shared_weights_from_file.shape}."
                        )

            # Attempt to call tie_weights() on the base model if its config suggests it
            # and if they are not already demonstrably tied.
            if base_model_instance.config.tie_word_embeddings:
                # Check if weights are actually tied (all relevant embedding/lm_head layers point to the same tensor object)
                input_embeds = base_model_instance.get_input_embeddings().weight
                lm_head_w = base_model_instance.get_output_embeddings().weight  # For Seq2Seq, lm_head and output_embeddings can be different concepts

                # A more robust check for mBART-like models involves checking against model.shared.weight if it exists
                shared_w = None
                if hasattr(base_model_instance.model, 'shared') and hasattr(base_model_instance.model.shared, 'weight'):
                    shared_w = base_model_instance.model.shared.weight

                are_tied_now = True
                if shared_w is not None:
                    if id(input_embeds) != id(shared_w): are_tied_now = False
                    if hasattr(base_model_instance.model.decoder, 'embed_tokens') and \
                            id(base_model_instance.model.decoder.embed_tokens.weight) != id(
                        shared_w): are_tied_now = False
                    if id(base_model_instance.lm_head.weight) != id(shared_w): are_tied_now = False
                else:  # If no model.shared, check if input and lm_head are tied
                    if id(input_embeds) != id(lm_head_w): are_tied_now = False

                if not are_tied_now:
                    model.logger.info(
                        "  Weights for embeddings/LM head are not currently tied. Attempting to call tie_weights().")
                    try:
                        base_model_instance.tie_weights()
                        model.logger.info("    Successfully called base_model_instance.tie_weights().")
                    except Exception as e_tie:
                        model.logger.warning(f"    Error calling tie_weights() on base model: {e_tie}")
                else:
                    model.logger.info("  Weights for embeddings/LM head appear to be already tied.")
        else:
            model.logger.warning(
                f"Key '{shared_weights_key_in_file}' not found in the checkpoint file. "
                f"Cannot apply manual fix for shared embeddings/LM head."
            )

        # --- Apply the fix for final_logits_bias ---
        # This is a separate parameter and might not be handled by tie_weights.
        final_logits_bias_key_in_file = model.base_model_prefix + ".final_logits_bias"
        if hasattr(base_model_instance, 'final_logits_bias') and base_model_instance.final_logits_bias is not None:
            if final_logits_bias_key_in_file in file_state_dict:
                bias_data_from_file = file_state_dict[final_logits_bias_key_in_file].clone().to(current_device)
                if base_model_instance.final_logits_bias.shape == bias_data_from_file.shape:
                    if not torch.allclose(base_model_instance.final_logits_bias.data, bias_data_from_file):
                        base_model_instance.final_logits_bias.data = bias_data_from_file
                        model.logger.info(
                            f"  Updated base_model_instance.final_logits_bias from '{final_logits_bias_key_in_file}'.")
                    else:
                        model.logger.info(
                            f"  base_model_instance.final_logits_bias already matches file data for '{final_logits_bias_key_in_file}'.")
                else:
                    model.logger.warning(
                        f"  Shape mismatch for final_logits_bias: model has {base_model_instance.final_logits_bias.shape}, "
                        f"file has {bias_data_from_file.shape} for key '{final_logits_bias_key_in_file}'."
                    )
            else:
                model.logger.warning(
                    f"  Key '{final_logits_bias_key_in_file}' not found in checkpoint for final_logits_bias.")

        return model

    def get_input_embeddings(self) -> nn.Embedding:
        """Returns the input embeddings layer of the base model."""
        return self.encoder_decoder_base_model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Embedding):
        """Sets the input embeddings layer of the base model."""
        self.encoder_decoder_base_model.set_input_embeddings(value)

    def resize_token_embeddings(
        self,
        new_num_tokens: Optional[int] = None,
        pad_to_multiple_of: Optional[int] = None,
        **kwargs,
    ) -> nn.Embedding:
        """
        Resizes the token embeddings of the base model and updates the model's config.

        Args:
            new_num_tokens (Optional[int]): The new number of tokens.
            pad_to_multiple_of (Optional[int]): Pad to a multiple of this value.

        Returns:
            nn.Embedding: The new embedding layer.
        """
        self.logger.info(
            f"Resizing token embeddings of GeneratorModel to new_num_tokens={new_num_tokens}, pad_to_multiple_of={pad_to_multiple_of}")
        new_embeddings = self.encoder_decoder_base_model.resize_token_embeddings(
            new_num_tokens, pad_to_multiple_of
        )
        self.config.vocab_size = new_embeddings.num_embeddings
        self.encoder_decoder_base_model.config.vocab_size = new_embeddings.num_embeddings

        if hasattr(self.encoder_decoder_base_model, "final_logits_bias") and \
                self.encoder_decoder_base_model.final_logits_bias is not None and \
                self.encoder_decoder_base_model.final_logits_bias.shape[-1] != self.config.vocab_size:
            self.logger.warning(
                f"Manually resizing final_logits_bias during GeneratorModel.resize_token_embeddings. "
                f"Current bias shape: {self.encoder_decoder_base_model.final_logits_bias.shape}, "
                f"Target vocab size: {self.config.vocab_size}"
            )
            current_bias = self.encoder_decoder_base_model.final_logits_bias
            new_bias = torch.zeros(1, self.config.vocab_size,
                                   device=current_bias.device, dtype=current_bias.dtype)
            copy_len = min(current_bias.shape[1], new_bias.shape[1])
            new_bias[:, :copy_len] = current_bias.data[:, :copy_len]
            self.encoder_decoder_base_model.final_logits_bias = nn.Parameter(new_bias)
            self.logger.info(f"final_logits_bias resized to {new_bias.shape}")

        self.logger.info(f"Token embeddings resized. New vocab_size: {self.config.vocab_size}")
        return new_embeddings

    def _compute_scores(
        self,
        doc_embs_projected: torch.Tensor,
        encoder_last_hidden_state: torch.Tensor,
        candidate_kp_masks: torch.Tensor,
        present_labels: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """
        Computes contrastive scores for extraction.

        Args:
            doc_embs_projected: Projected document embeddings (B, D_model).
            encoder_last_hidden_state: Last hidden state from the encoder (B, L_src, D_model).
            candidate_kp_masks: Masks indicating candidate keyphrase spans (B, N_cands, L_src).
            present_labels: Binary labels indicating if candidates are positive (B, N_cands).

        Returns:
            A tuple containing:
            - List of all scores per sample.
            - List of all labels per sample.
            - List of contrastive logits per sample (for NT-Xent loss).
        """
        try:
            if candidate_kp_masks.dim() != 3:
                raise RuntimeError(
                    f"candidate_kp_masks must be 3D. Got {candidate_kp_masks.dim()}D."
                )
            # Normalize masks for weighted pooling of candidate embeddings
            mask_sums = candidate_kp_masks.sum(dim=2, keepdim=True) + 1e-9
            normalized_masks = candidate_kp_masks / mask_sums
            # Pool candidate embeddings using their normalized masks
            cand_kp_embs_pooled = torch.bmm(normalized_masks, encoder_last_hidden_state)
            cand_kp_embs_projected = torch.tanh(self.kp_extractor(cand_kp_embs_pooled))
            return compute_contrastive_scores(
                candidate_embs=cand_kp_embs_projected,
                doc_embs=doc_embs_projected,
                labels=present_labels,
                device=self.device,
            )
        except Exception as e:
            self.logger.error(f"Exception in _compute_scores: {str(e)}", exc_info=True)
            raise RuntimeError(f"Score computation failed: {str(e)}") from e

    def forward(
        self,
        src_input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        candidate_masks: Optional[torch.Tensor] = None,
        present_labels: Optional[torch.Tensor] = None,
        candidate_strings_batch: Optional[List[List[str]]] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Dict[str, Optional[torch.Tensor]], Tuple[torch.Tensor, ...]]:
        """
        Forward pass of the GeneratorModel.

        Computes generation loss and extraction loss.

        Args:
            src_input_ids (torch.Tensor): Source input token IDs.
            attention_mask (Optional[torch.Tensor]): Attention mask for source inputs.
            labels (Optional[torch.Tensor]): Target token IDs for sequence generation (decoder targets).
            candidate_masks (Optional[torch.Tensor]): Masks for present keyphrase candidates in the source.
                                                     Shape: (batch_size, num_candidates, seq_length).
            present_labels (Optional[torch.Tensor]): Labels (0/1) for each candidate keyphrase.
                                                    Shape: (batch_size, num_candidates).
            candidate_strings_batch (Optional[List[List[str]]]): List of candidate strings, not used in loss computation.
            return_dict (Optional[bool]): Whether to return a dictionary of outputs.

        Returns:
            Union[Dict[str, Optional[torch.Tensor]], Tuple[torch.Tensor, ...]]:
            A dictionary (if `return_dict=True`) or a tuple containing:
            - 'loss': Total combined loss.
            - 'gen_loss': Generation loss.
            - 'ext_loss': Extraction loss.
            - 'logits': Logits from the extraction head (for metrics).
            - 'labels': Labels for the extraction head (for metrics).
        """
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        model_outputs = self.encoder_decoder_base_model(
            input_ids=src_input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            return_dict=True,
        )
        gen_loss = (
            model_outputs.loss
            if model_outputs.loss is not None
            else torch.tensor(0.0, device=self.device)
        )

        ext_loss = torch.tensor(0.0, device=self.device)
        metric_logits: Optional[torch.Tensor] = None
        metric_labels: Optional[torch.Tensor] = None

        can_do_extraction = (
            candidate_masks is not None
            and candidate_masks.numel() > 0
            and present_labels is not None
            and present_labels.numel() > 0
            and model_outputs.encoder_last_hidden_state is not None
        )

        if can_do_extraction:
            encoder_last_hidden_state = model_outputs.encoder_last_hidden_state
            # Use the first token embedding from encoder output as document representation
            doc_embedding_from_encoder = encoder_last_hidden_state[:, 0, :]
            doc_embs_projected = torch.tanh(
                self.doc_extractor(doc_embedding_from_encoder)
            )

            all_logits_list, all_labels_list, contrastive_logits_list = (
                self._compute_scores(
                    doc_embs_projected,
                    encoder_last_hidden_state,
                    candidate_masks,  # type: ignore
                    present_labels,
                )
            )

            if contrastive_logits_list:
                padded_contrastive_logits = pad_tensors(
                    contrastive_logits_list, padding_value=float("-inf")
                )
                # Ensure there are at least two elements for contrastive loss (positive and negatives)
                if (
                    padded_contrastive_logits.numel() > 0
                    and padded_contrastive_logits.size(1) >= 2
                ):
                    ext_loss = self.loss_fct_ntxent(padded_contrastive_logits)

            if all_logits_list:
                metric_logits = pad_tensors(
                    all_logits_list, padding_value=float("-inf")
                )
            if all_labels_list:
                metric_labels = pad_tensors(all_labels_list, padding_value=-100)

        total_loss = gen_loss + self.config.gamma * ext_loss

        output_payload = {
            "loss": total_loss,
            "gen_loss": gen_loss,
            "ext_loss": ext_loss,
            "logits": metric_logits,
            "labels": metric_labels,
        }

        if not return_dict:
            return tuple(
                output_payload[k]
                for k in ["loss", "gen_loss", "ext_loss", "logits", "labels"]
            )
        return output_payload

    @torch.no_grad()
    def extract(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        candidate_kp_masks: torch.Tensor,
    ) -> List[List[int]]:
        """
        Performs keyphrase extraction from the input text based on candidate masks.

        Args:
            input_ids (torch.Tensor): Source input token IDs (B, L_src).
            attention_mask (torch.Tensor): Attention mask for source inputs (B, L_src).
            candidate_kp_masks (torch.Tensor): Float tensor indicating candidate keyphrase spans
                                               (B, N_cands, L_src). Values are typically 0 or 1.

        Returns:
            List[List[int]]: A list of lists, where each inner list contains the original indices
                             of the selected candidates for the corresponding input sample.
        """
        self.eval()
        if candidate_kp_masks.dim() != 3:
            raise RuntimeError("candidate_kp_masks must be 3D.")
        if candidate_kp_masks.size(0) != input_ids.size(0):
            raise RuntimeError(
                "Batch size mismatch between input_ids and candidate_kp_masks."
            )

        encoder_outputs = self.encoder_decoder_base_model.get_encoder()(
            input_ids, attention_mask=attention_mask, return_dict=True
        )
        last_hidden = encoder_outputs.last_hidden_state  # (B, L_src, D_model)
        # Use CLS-like embedding (first token) for document representation
        doc_embs_projected = torch.tanh(
            self.doc_extractor(last_hidden[:, 0])
        )  # (B, D_model)

        # Pool candidate embeddings using their masks
        mask_sums = (
            candidate_kp_masks.sum(dim=2, keepdim=True) + 1e-9
        )  # (B, N_cands, 1)
        normalized_masks = candidate_kp_masks / mask_sums  # (B, N_cands, L_src)
        cand_kp_embs_pooled = torch.bmm(
            normalized_masks, last_hidden
        )  # (B, N_cands, D_model)
        cand_kp_embs_projected = torch.tanh(
            self.kp_extractor(cand_kp_embs_pooled)
        )  # (B, N_cands, D_model)

        batch_selected_candidate_indices: List[List[int]] = []

        for i in range(input_ids.size(0)):  # Iterate over samples in batch
            doc_emb_single_proj = doc_embs_projected[i]  # (D_model)
            cand_embs_single_proj = cand_kp_embs_projected[i]  # (N_cands, D_model)

            # Filter out dummy/empty candidates based on their masks
            valid_cand_mask_for_sample = (
                candidate_kp_masks[i].sum(dim=1)
                > 1e-5  # if sum of mask is near zero, it's not a valid candidate
            )  # (N_cands), boolean

            if not valid_cand_mask_for_sample.any():
                batch_selected_candidate_indices.append([])
                continue

            active_cand_embs = cand_embs_single_proj[
                valid_cand_mask_for_sample
            ]  # (N_active_cands, D_model)
            # Get original indices of these active candidates
            original_indices_of_active_candidates = valid_cand_mask_for_sample.nonzero(
                as_tuple=False
            ).squeeze(-1)  # (N_active_cands)

            if active_cand_embs.numel() == 0:
                batch_selected_candidate_indices.append([])
                continue

            scores = F.cosine_similarity(
                active_cand_embs,
                doc_emb_single_proj.unsqueeze(0).expand_as(active_cand_embs),
                dim=1,
            )  # (N_active_cands)

            selected_indices_within_active = select_candidates_indices(
                scores=scores,
                theta=self.config.theta,
                top_k=self.config.extraction_top_k,
            )

            selected_original_indices_tensor = original_indices_of_active_candidates[
                selected_indices_within_active
            ]
            batch_selected_candidate_indices.append(
                selected_original_indices_tensor.tolist()
            )

        return batch_selected_candidate_indices

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Generates sequences using the base encoder-decoder model.

        Ensures that essential generation parameters (pad_token_id, eos_token_id,
        decoder_start_token_id) are set from the model's configuration if not
        provided in `kwargs`.

        Args:
            input_ids (Optional[torch.Tensor]): Input token IDs for the encoder.
            attention_mask (Optional[torch.Tensor]): Attention mask for the input_ids.
            **kwargs: Additional keyword arguments passed to the base model's `generate` method.

        Returns:
            torch.Tensor: The generated token IDs.
        """
        self.eval()
        gen_params = {
            "pad_token_id": self.config.pad_token_id,
            "eos_token_id": self.config.eos_token_id,
            "decoder_start_token_id": self.config.decoder_start_token_id,
            **kwargs,
        }
        gen_params = {k: v for k, v in gen_params.items() if v is not None}

        return self.encoder_decoder_base_model.generate(
            input_ids=input_ids, attention_mask=attention_mask, **gen_params
        )


class RankerModel(PreTrainedModel):
    """
    A custom ranker model for scoring candidate keyphrases against a document.

    It wraps a base encoder model (e.g., BERT, RoBERTa) and uses projected
    embeddings of the document and candidate keyphrases to compute contrastive scores.
    The model is trained using NT-Xent loss.

    Args:
        config (RankerConfig): The configuration instance for this model.
        tokenizer (Optional[PreTrainedTokenizerFast]): The tokenizer associated with this model.
            Used to ensure consistency of vocabulary size and special token IDs.
    """

    config_class = RankerConfig
    base_model_prefix = "encoder_base_model"

    def __init__(
        self, config: RankerConfig, tokenizer: Optional[PreTrainedTokenizerFast] = None
    ):
        super().__init__(config)
        self.logger = FileLogger.get_logger()

        try:
            base_hf_config = AutoConfig.from_pretrained(config.base_model_name_or_path)
        except Exception as e:
            self.logger.error(
                f"Failed to load base_hf_config from {config.base_model_name_or_path}: {e}"
            )
            raise

        self.config.is_encoder_decoder = False
        if self.config.is_encoder_decoder:
            self.logger.warning(
                f"Base model {config.base_model_name_or_path} for RankerModel is an encoder-decoder. Usually encoder-only is expected."
            )

        if self.config.d_model is None:
            self.config.d_model = base_hf_config.d_model
        self.d_model = self.config.d_model

        if self.config.pad_token_id is None and tokenizer:
            self.config.pad_token_id = tokenizer.pad_token_id
        if (
            self.config.bos_token_id is None and tokenizer
        ):  # Though less critical for encoder-only
            self.config.bos_token_id = tokenizer.bos_token_id

        self.encoder_base_model = AutoModel.from_pretrained(
            config.base_model_name_or_path, config=base_hf_config
        )

        if self.config.vocab_size != self.encoder_base_model.config.vocab_size:
            self.logger.info(f"RankerModel __init__: Aligning self.config.vocab_size ({self.config.vocab_size}) "
                             f"to base model's vocab_size ({self.encoder_base_model.config.vocab_size}).")
            self.config.vocab_size = self.encoder_base_model.config.vocab_size

        self.doc_projector = nn.Linear(self.d_model, self.d_model)
        self.kp_projector = nn.Linear(self.d_model, self.d_model)
        nn.init.orthogonal_(self.doc_projector.weight)
        nn.init.orthogonal_(self.kp_projector.weight)
        if self.doc_projector.bias is not None:
            nn.init.zeros_(self.doc_projector.bias)
        if self.kp_projector.bias is not None:
            nn.init.zeros_(self.kp_projector.bias)

        self.loss_fct_ntxent = NTXentLoss(config.nt_xent_temperature, reduction="mean")
        self._tokenizer_ref = tokenizer

    def get_input_embeddings(self) -> nn.Embedding:
        """Returns the input embeddings layer of the base model."""
        return self.encoder_base_model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Embedding):
        """Sets the input embeddings layer of the base model."""
        self.encoder_base_model.set_input_embeddings(value)

    def resize_token_embeddings(
        self,
        new_num_tokens: Optional[int] = None,
        pad_to_multiple_of: Optional[int] = None,
        **kwargs,
    ) -> nn.Embedding:
        """
        Resizes the token embeddings of the base model and updates the model's config.

        Args:
            new_num_tokens (Optional[int]): The new number of tokens.
            pad_to_multiple_of (Optional[int]): Pad to a multiple of this value.

        Returns:
            nn.Embedding: The new embedding layer.
        """
        new_embeddings = self.encoder_base_model.resize_token_embeddings(
            new_num_tokens, pad_to_multiple_of, **kwargs
        )
        self.config.vocab_size = new_embeddings.num_embeddings
        # self.encoder_base_model.config.vocab_size = new_embeddings.num_embeddings
        return new_embeddings

    def _get_embeddings(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        is_candidate: bool = False,
    ) -> torch.Tensor:
        """
        Helper function to get CLS token embeddings for documents or candidates.

        Args:
            input_ids (torch.Tensor): Token IDs. Shape (B, L) for docs, (B, N_cands, L_cand) for cands.
            attention_mask (Optional[torch.Tensor]): Attention mask.
            is_candidate (bool): Flag to indicate if processing candidates.

        Returns:
            torch.Tensor: Projected CLS embeddings. Shape (B, D_model) for docs,
                          (B, N_cands, D_model) for candidates.
        """
        if attention_mask is None:
            pad_id_to_use = self.config.pad_token_id
            if pad_id_to_use is None:
                pad_id_to_use = (self._tokenizer_ref.pad_token_id if self._tokenizer_ref else 0)
            attention_mask = (input_ids != pad_id_to_use).long()

        projector = self.kp_projector if is_candidate else self.doc_projector

        # Determine if the base model is T5-like to call .encoder explicitly
        is_t5_like = hasattr(self.encoder_base_model, 'encoder') and \
                     hasattr(self.encoder_base_model.config, 'model_type') and \
                     "t5" in self.encoder_base_model.config.model_type.lower()

        if is_candidate:
            if input_ids.dim() != 3:
                raise RuntimeError(f"Candidate input_ids must be 3D. Got {input_ids.dim()}D ({input_ids.shape})")
            bs, num_cands, seq_len = input_ids.size()
            flat_input_ids = input_ids.view(bs * num_cands, seq_len)
            flat_attn_mask = attention_mask.view(bs * num_cands, seq_len)

            if flat_input_ids.numel() == 0:
                return torch.empty(bs, num_cands, self.d_model,
                                   device=input_ids.device, dtype=projector.weight.dtype)

            if is_t5_like:
                # self.logger.debug("Using T5-like encoder for candidate embeddings")
                model_outputs = self.encoder_base_model.encoder(
                    input_ids=flat_input_ids, attention_mask=flat_attn_mask, return_dict=True
                )
            else:  # For BERT, E5, etc.
                # self.logger.debug("Using standard AutoModel for candidate embeddings")
                model_outputs = self.encoder_base_model(
                    input_ids=flat_input_ids, attention_mask=flat_attn_mask, return_dict=True
                )

            # Assuming CLS token or equivalent is at index 0 of the last hidden state
            # For T5 encoder, this is the representation of the <pad> token if not masked, or last non-pad token.
            # For BERT-like models, this is the [CLS] token.
            # FRIDA might have specific recommendations for pooling. Defaulting to [:, 0, :].
            cls_emb_flat = model_outputs.last_hidden_state[:, 0, :]
            cls_emb = cls_emb_flat.view(bs, num_cands, self.d_model)
        else:  # Document processing
            if input_ids.dim() != 2:
                raise RuntimeError(f"Document input_ids must be 2D. Got {input_ids.dim()}D ({input_ids.shape})")
            if input_ids.numel() == 0:
                return torch.empty(input_ids.size(0), self.d_model,
                                   device=input_ids.device, dtype=projector.weight.dtype)

            if is_t5_like:
                # self.logger.debug("Using T5-like encoder for document embeddings")
                model_outputs = self.encoder_base_model.encoder(
                    input_ids=input_ids, attention_mask=attention_mask, return_dict=True
                )
            else:
                # self.logger.debug("Using standard AutoModel for document embeddings")
                model_outputs = self.encoder_base_model(
                    input_ids=input_ids, attention_mask=attention_mask, return_dict=True
                )
            cls_emb = model_outputs.last_hidden_state[:, 0, :]

        return torch.tanh(projector(cls_emb))

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        # English: Call the original from_pretrained method of the parent class.
        # This handles loading the configuration, instantiating the model via __init__,
        # and then loading the state_dict, applying base_model_prefix for nested models.
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        model.logger.info(f"RankerModel.from_pretrained: Initial load complete for {pretrained_model_name_or_path}.")
        model.logger.info(f"  Base model prefix used: '{model.base_model_prefix}'")
        model.logger.info(f"  encoder_base_model type: {type(model.encoder_base_model)}")

        if hasattr(model.encoder_base_model, 'embeddings') and \
                hasattr(model.encoder_base_model.embeddings, 'word_embeddings') and \
                hasattr(model.encoder_base_model.embeddings.word_embeddings, 'weight'):

            emb_weights = model.encoder_base_model.embeddings.word_embeddings.weight.data
            # Check if it's not all zeros or a very uniform value (simple check)
            if torch.abs(emb_weights.mean()) < 1e-6 and torch.abs(
                    emb_weights.std() - 0.02) < 1e-3:  # Typical init for some models
                model.logger.warning(
                    "  Heuristic check: Embedding weights of encoder_base_model seem close to default initialization.")
            else:
                model.logger.info(
                    "  Heuristic check: Embedding weights of encoder_base_model seem populated (non-default).")

        if "t5" in model.encoder_base_model.config.model_type.lower():
            model.logger.info("  Base model is T5-like. Checking for shared embeddings.")

            checkpoint_file_path = None
            if os.path.isdir(pretrained_model_name_or_path):
                weights_file_st = os.path.join(pretrained_model_name_or_path, "model.safetensors")
                weights_file_bin = os.path.join(pretrained_model_name_or_path, "pytorch_model.bin")
                if os.path.exists(weights_file_st):
                    checkpoint_file_path = weights_file_st
                elif os.path.exists(weights_file_bin):
                    checkpoint_file_path = weights_file_bin

            if checkpoint_file_path:
                file_state_dict_ranker = None
                try:
                    if checkpoint_file_path.endswith(".safetensors"):
                        try:
                            from safetensors.torch import load_file as load_safetensors_file_local
                            file_state_dict_ranker = load_safetensors_file_local(checkpoint_file_path, device="cpu")
                        except ImportError:
                            pass  # Handled by next elif
                    if file_state_dict_ranker is None and checkpoint_file_path.endswith(
                            (".bin", ".pt")):  # Check .bin if .safetensors failed or wasn't primary
                        file_state_dict_ranker = torch.load(checkpoint_file_path, map_location="cpu")
                except Exception as e_load_ranker:
                    model.logger.warning(f"  Could not load state_dict for T5 fix: {e_load_ranker}")

                if file_state_dict_ranker:
                    shared_key_in_file = model.base_model_prefix + ".shared.weight"  # e.g. "encoder_base_model.shared.weight"
                    base_t5_instance = model.encoder_base_model  # This is a T5Model

                    if shared_key_in_file in file_state_dict_ranker:
                        shared_w_file = file_state_dict_ranker[shared_key_in_file].clone().to(base_t5_instance.device)

                        if hasattr(base_t5_instance, 'shared') and hasattr(base_t5_instance.shared, 'weight') and \
                                base_t5_instance.shared.weight.shape == shared_w_file.shape:
                            if not torch.allclose(base_t5_instance.shared.weight.data, shared_w_file):
                                base_t5_instance.shared.weight.data = shared_w_file
                                model.logger.info(
                                    f"  Manually updated Ranker's base T5 model: '{model.base_model_prefix}.shared.weight'.")
                            else:
                                model.logger.info(
                                    f"  Ranker's base T5 model: '{model.base_model_prefix}.shared.weight' already matches file.")
                        else:
                            model.logger.warning(
                                f"  '{model.base_model_prefix}.shared.weight' in Ranker's T5 base model has mismatched shape or does not exist for update.")
                    else:
                        model.logger.warning(
                            f"  Key '{shared_key_in_file}' not found in checkpoint for Ranker's T5 base model fix.")
            else:
                model.logger.info("  Not a local directory, or weights file missing for Ranker's T5 base model fix.")

        model.logger.info("RankerModel.from_pretrained: Post-processing/fix attempt complete.")

    def forward(
        self,
        src_input_ids: torch.Tensor,
        src_attention_mask: torch.Tensor,
        candidate_ids: torch.Tensor,
        candidate_attention_mask: torch.Tensor,
        cand_labels: torch.Tensor,
        candidate_strings_batch: Optional[List[List[str]]] = None,
        doc_ids: Optional[List[str]] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Dict[str, Optional[torch.Tensor]], Tuple[torch.Tensor, ...]]:
        """
        Forward pass of the RankerModel.

        Computes contrastive loss between document embeddings and candidate embeddings.

        Args:
            src_input_ids (torch.Tensor): Source document token IDs (B, L_src).
            src_attention_mask (torch.Tensor): Attention mask for source documents.
            candidate_ids (torch.Tensor): Candidate keyphrase token IDs (B, N_cands, L_cand).
            candidate_attention_mask (torch.Tensor): Attention mask for candidates.
            cand_labels (torch.Tensor): Labels (0/1) for each candidate (B, N_cands).
            candidate_strings_batch (Optional[List[List[str]]]): Not used in loss computation.
            doc_ids (Optional[List[str]]): Not used in loss computation.
            return_dict (Optional[bool]): Whether to return a dictionary of outputs.

        Returns:
            Union[Dict[str, Optional[torch.Tensor]], Tuple[torch.Tensor, ...]]:
            A dictionary (if `return_dict=True`) or a tuple containing:
            - 'loss': Contrastive loss.
            - 'logits': Raw scores for each candidate (for metrics).
            - 'labels': Candidate labels (for metrics).
        """
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        doc_embs = self._get_embeddings(
            src_input_ids, attention_mask=src_attention_mask, is_candidate=False
        )  # (B, D_model)
        cand_embs = self._get_embeddings(
            candidate_ids, attention_mask=candidate_attention_mask, is_candidate=True
        )  # (B, N_cands, D_model)

        all_logits_list, all_labels_list, contrastive_logits_list = (
            compute_contrastive_scores(
                candidate_embs=cand_embs,  # (B, N_cands, D_model)
                doc_embs=doc_embs,  # (B, D_model)
                labels=cand_labels,  # (B, N_cands)
                device=self.device,
            )
        )
        loss = torch.tensor(0.0, device=self.device)
        if contrastive_logits_list:
            padded_contrastive_logits = pad_tensors(
                contrastive_logits_list, padding_value=float("-inf")
            )
            # Ensure there are at least two elements for contrastive loss
            if (
                padded_contrastive_logits.numel() > 0
                and padded_contrastive_logits.size(1) >= 2
            ):
                loss = self.loss_fct_ntxent(padded_contrastive_logits)

        metric_logits: Optional[torch.Tensor] = None
        metric_labels: Optional[torch.Tensor] = None
        if all_logits_list:
            metric_logits = pad_tensors(all_logits_list, padding_value=float("-inf"))
        if all_labels_list:
            metric_labels = pad_tensors(
                all_labels_list, padding_value=-100
            )  # -100 for padding

        output_payload = {
            "loss": loss,
            "logits": metric_logits,
            "labels": metric_labels,
        }

        if not return_dict:
            return (
                output_payload["loss"],
                output_payload["logits"],
                output_payload["labels"],
            )
        return output_payload

    @torch.no_grad()
    def rank(
        self,
        src_input_ids: torch.Tensor,
        candidate_ids: torch.Tensor,
        candidate_attention_mask: torch.Tensor,
    ) -> List[List[int]]:
        """
        Ranks candidate keyphrases against the source document.

        Args:
            src_input_ids (torch.Tensor): Source document token IDs (B, L_src).
            candidate_ids (torch.Tensor): Candidate keyphrase token IDs (B, N_cands, L_cand_seq).
            candidate_attention_mask (torch.Tensor): Attention mask for candidates (B, N_cands, L_cand_seq).

        Returns:
            List[List[int]]: A list of lists, where each inner list contains the original indices
                             of the selected (ranked) candidates for the corresponding input sample.
        """
        self.eval()

        pad_id_to_use = self.config.pad_token_id
        if pad_id_to_use is None:
            pad_id_to_use = (
                self._tokenizer_ref.pad_token_id if self._tokenizer_ref else 0
            )

        src_attention_mask = (src_input_ids != pad_id_to_use).long()

        doc_embs = self._get_embeddings(
            src_input_ids, attention_mask=src_attention_mask, is_candidate=False
        )  # (B, D_model)
        cand_embs = self._get_embeddings(
            candidate_ids, attention_mask=candidate_attention_mask, is_candidate=True
        )  # (B, N_cands, D_model)

        # Expand doc_embs to match cand_embs shape for broadcasting cosine similarity
        doc_embs_expanded = doc_embs.unsqueeze(1).expand_as(
            cand_embs
        )  # (B, N_cands, D_model)

        scores = F.cosine_similarity(
            cand_embs, doc_embs_expanded, dim=2
        )  # (B, N_cands)

        batch_selected_original_indices: List[List[int]] = []

        for i in range(scores.size(0)):  # Iterate over samples in batch
            sample_scores = scores[i]  # (N_cands)
            # Identify valid (non-padding) candidates for this sample
            sample_cand_attn_sum = candidate_attention_mask[i].sum(
                dim=1
            )  # Sum masks along seq_len dim -> (N_cands)
            valid_cand_mask_for_sample = (
                sample_cand_attn_sum
                > 0  # True if candidate has at least one non-pad token
            )  # Boolean tensor (N_cands)

            if not valid_cand_mask_for_sample.any():
                batch_selected_original_indices.append([])
                continue

            active_scores = sample_scores[
                valid_cand_mask_for_sample
            ]  # (N_active_cands)
            # Get original indices of these active candidates
            original_indices_of_active_candidates = valid_cand_mask_for_sample.nonzero(
                as_tuple=False
            ).squeeze(-1)  # (N_active_cands)

            if active_scores.numel() == 0:
                batch_selected_original_indices.append([])
                continue

            selected_indices_within_active = select_candidates_indices(
                scores=active_scores,
                theta=self.config.theta,
                top_k=self.config.ranker_top_k,
            )

            final_selected_original_indices = original_indices_of_active_candidates[
                selected_indices_within_active
            ]
            batch_selected_original_indices.append(
                final_selected_original_indices.tolist()
            )

        return batch_selected_original_indices


class TokenizerLoader:
    """
    Handles loading and configuring a HuggingFace `PreTrainedTokenizerFast`.

    This class centralizes tokenizer loading logic, including adding custom tokens
    and ensuring necessary special tokens like `pad_token` are set.

    Args:
        args (argparse.Namespace): Parsed command-line arguments containing tokenizer
                                   configuration (e.g., `tokenizer_name_or_path`,
                                   `model_name_or_path`, `custom_sep_token`).
    """

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.tokenizer: Optional[PreTrainedTokenizerFast] = None
        self.logger = FileLogger.get_logger()

    def load_tokenizer(self) -> PreTrainedTokenizerFast:
        """
        Loads or retrieves the cached tokenizer.

        It determines the tokenizer identifier, loads it using `AutoTokenizer`,
        adds any specified custom tokens (like `custom_sep_token`), and ensures
        a `pad_token` is defined.

        Returns:
            PreTrainedTokenizerFast: The loaded and configured tokenizer.

        Raises:
            ValueError: If the tokenizer cannot be loaded from the specified path/identifier.
        """
        if self.tokenizer:
            return self.tokenizer

        tokenizer_id_to_load = (
            self.args.tokenizer_name_or_path or self.args.model_name_or_path
        )
        self.logger.info(f"Loading tokenizer from: {tokenizer_id_to_load}")

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_id_to_load, use_fast=True, truncation_side="right"
            )

            additional_custom_tokens = []
            if hasattr(self.args, "custom_sep_token") and self.args.custom_sep_token:
                custom_sep = self.args.custom_sep_token
                if not (
                    custom_sep in tokenizer.vocab
                    or any(
                        added_tok.content == custom_sep
                        for added_tok in tokenizer.added_tokens_decoder.values()
                    )
                ):
                    additional_custom_tokens.append(custom_sep)
                    self.logger.info(
                        f"Will add custom_sep_token '{custom_sep}' as an additional token."
                    )

            if additional_custom_tokens:
                # Add as regular tokens, not special_tokens=True, so they are not automatically skipped.
                # Dataset processing logic will handle their specific roles.
                tokenizer.add_tokens(additional_custom_tokens, special_tokens=False)
                self.logger.info(
                    f"Added {len(additional_custom_tokens)} custom token(s) to tokenizer: {additional_custom_tokens}. Vocab size now: {len(tokenizer)}"
                )

            self.tokenizer = tokenizer
            if hasattr(self.args, "custom_sep_token") and self.args.custom_sep_token:
                custom_sep_id = self.tokenizer.convert_tokens_to_ids(
                    self.args.custom_sep_token
                )
                self.logger.info(
                    f"Custom SEP for formatting: '{self.args.custom_sep_token}' (ID: {custom_sep_id}). Treated as literal by dataset."
                )

            if hasattr(self.args, "custom_bos_token") and self.args.custom_bos_token:
                # This custom_bos_token is a string prefix, its token ID might be logged
                # but the dataset logic handles prepending the string, not necessarily using its ID directly as BOS.
                # If it's a single token and in vocab, its ID can be logged.
                # If it's multi-token string or not in vocab, conversion might be more complex.
                # For simplicity, just log its presence and intent.
                self.logger.info(
                    f"Custom BOS string for source prefix: '{self.args.custom_bos_token}'. Handled by dataset logic."
                )

            if self.tokenizer.pad_token is None:
                if self.tokenizer.eos_token is not None:
                    self.logger.info(
                        f"Tokenizer pad_token is None. Setting to eos_token: '{self.tokenizer.eos_token}'"
                    )
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                else:
                    fallback_pad = "<pad>"
                    # Check if "<pad>" is already part of the vocabulary or added tokens.
                    if not (
                        fallback_pad in tokenizer.vocab
                        or any(
                            t.content == fallback_pad
                            for t in tokenizer.added_tokens_decoder.values()
                        )
                    ):
                        # Add as a special token, as it's a fundamental padding token.
                        tokenizer.add_tokens([fallback_pad], special_tokens=True)
                        self.logger.info(
                            f"Tokenizer pad_token and eos_token are None. Added '{fallback_pad}' as pad_token (special)."
                        )
                    else:
                        self.logger.info(
                            f"Tokenizer pad_token and eos_token are None. Using existing '{fallback_pad}' as pad_token."
                        )
                    self.tokenizer.pad_token = fallback_pad
            self.logger.info(
                f"Using pad_token: '{self.tokenizer.pad_token}' (ID: {self.tokenizer.pad_token_id})"
            )
            self.logger.info(
                f"Using eos_token: '{self.tokenizer.eos_token}' (ID: {self.tokenizer.eos_token_id})"
            )
            self.logger.info(
                f"Using bos_token: '{self.tokenizer.bos_token}' (ID: {self.tokenizer.bos_token_id})"
            )
            self.logger.info(
                f"Using unk_token: '{self.tokenizer.unk_token}' (ID: {self.tokenizer.unk_token_id})"
            )
            if hasattr(self.tokenizer, "sep_token") and self.tokenizer.sep_token:
                self.logger.info(
                    f"Using sep_token: '{self.tokenizer.sep_token}' (ID: {self.tokenizer.sep_token_id})"
                )
            if hasattr(self.tokenizer, "cls_token") and self.tokenizer.cls_token:
                self.logger.info(
                    f"Using cls_token: '{self.tokenizer.cls_token}' (ID: {self.tokenizer.cls_token_id})"
                )

            return self.tokenizer
        except Exception as e:
            self.logger.critical(
                f"Tokenizer initialization from {tokenizer_id_to_load} failed.",
                exc_info=True,
            )
            raise ValueError(
                f"Could not load tokenizer from {tokenizer_id_to_load}"
            ) from e
