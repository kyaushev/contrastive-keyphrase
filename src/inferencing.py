import argparse
import os
from typing import List, Optional
import pandas as pd
import torch
from tqdm import tqdm

from src.modelling import GeneratorModel, RankerModel, TokenizerLoader
from src.logger import FileLogger
from src.utils import get_data_loader, cleanup_memory
from transformers import PreTrainedTokenizerFast


class GeneratorInference:
    """
    Handles inference for the GeneratorModel, including keyphrase extraction,
    absent keyphrase generation, and candidate generation for ranking.

    Args:
        args (argparse.Namespace): Parsed command-line arguments containing
            configurations for model paths, data paths, inference parameters,
            and output directories.
    """

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.split = getattr(self.args, "split", "test")
        self.logger = FileLogger.get_logger()

        self.custom_sep_token = getattr(self.args, "custom_sep_token", "<sep>")
        self.trained_model_path = str(self.args.model_name_or_path).rstrip(" /\\")
        self.model_name_sanitized = os.path.basename(self.trained_model_path)

        self.tokenizer: Optional[PreTrainedTokenizerFast] = None
        self.model: Optional[GeneratorModel] = None
        self.loader: Optional[torch.utils.data.DataLoader] = None
        self.theta_extraction: float = args.theta

        self.output_base_dir = os.path.join(
            args.data_dir, args.dataset_name, "predictions", self.model_name_sanitized
        )
        os.makedirs(self.output_base_dir, exist_ok=True)
        self.output_extracted_path = os.path.join(
            self.output_base_dir, f"{self.split}_extracted_present_kps.parquet"
        )
        self.output_generated_path = os.path.join(
            self.output_base_dir, f"{self.split}_generated_absent_kps.parquet"
        )
        self.output_generated_cands_path = os.path.join(
            self.output_base_dir,
            f"{self.split}_{self.model_name_sanitized}_absent_cands.parquet",
        )

        if not hasattr(args, "device") or not args.device:
            args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger.info(f"GeneratorInference using device: {args.device}")
        self._init_components_and_load_model()

    def _init_components_and_load_model(self):
        """
        Initializes tokenizer, model, and DataLoader.

        Loads the GeneratorModel and its tokenizer from the path specified in
        `args.model_name_or_path`. It also sets up the DataLoader for the
        specified data split.

        Raises:
            FileNotFoundError: If the trained model path does not exist.
            Exception: If model or tokenizer loading fails for other reasons.
        """
        self.logger.info(
            f"Loading Generator model and tokenizer from: {self.trained_model_path}"
        )
        if not os.path.isdir(self.trained_model_path):
            self.logger.error(
                f"Trained model path not found: {self.trained_model_path}. Cannot perform inference."
            )
            raise FileNotFoundError(
                f"Trained model path not found: {self.trained_model_path}"
            )

        try:
            temp_tokenizer_args = argparse.Namespace(**vars(self.args))
            temp_tokenizer_args.model_name_or_path = self.trained_model_path
            temp_tokenizer_args.tokenizer_name_or_path = self.trained_model_path

            self.tokenizer = TokenizerLoader(temp_tokenizer_args).load_tokenizer()
            self.model = GeneratorModel.from_pretrained(
                self.trained_model_path, tokenizer=self.tokenizer
            )
            self.model.to(self.args.device)
            self.model.eval()
            self.logger.info("GeneratorModel loaded successfully.")

            if hasattr(self.model.config, "theta"):
                self.theta_extraction = self.model.config.theta
                self.logger.info(
                    f"Using theta_extraction = {self.theta_extraction:.4f} from model config."
                )
            else:
                self.logger.info(
                    f"theta not found in model config. Using args.theta = {self.args.theta:.4f} for extraction."
                )
        except Exception as e:
            self.logger.error(
                f"Failed to load Generator model or tokenizer: {e}", exc_info=True
            )
            raise

        current_split_batch_size_attr = f"{self.split}_batch_size"
        batch_size_for_loader = getattr(
            self.args,
            current_split_batch_size_attr,
            getattr(self.args, "valid_batch_size", 8),
        )
        temp_loader_args = argparse.Namespace(**vars(self.args))
        setattr(temp_loader_args, "train_batch_size", batch_size_for_loader)
        setattr(temp_loader_args, "valid_batch_size", batch_size_for_loader)
        setattr(temp_loader_args, "test_batch_size", batch_size_for_loader)
        self.loader = get_data_loader(temp_loader_args, self.tokenizer, self.split)

    @torch.no_grad()
    def extract(self):
        """
        Extracts present keyphrases from the dataset split.

        Uses the model's extraction head. The `theta` for thresholding and
        `extraction_top_k` are taken from the loaded model's configuration.
        Results (comma-separated strings of extracted keyphrases per document)
        are saved to a Parquet file.
        """
        if not self.model or not self.loader or not self.tokenizer:
            self.logger.error("Components not initialized for extraction.")
            return
        self.logger.info(
            f"Extracting present KPs for '{self.split}' (theta={self.theta_extraction:.4f}, top_k={self.model.config.extraction_top_k})..."
        )
        self.model.eval()
        all_extracted_strs: List[str] = []

        for batch in tqdm(
            self.loader, desc=f"Extracting ({self.split})", ncols=100, leave=True
        ):
            input_ids = batch["src_input_ids"].to(self.args.device)
            att_mask = batch["attention_mask"].to(self.args.device)
            cand_masks_float = batch["candidate_masks"].to(self.args.device)
            cand_strings_batch = batch["candidate_strings_batch"]

            if cand_masks_float.numel() == 0 or cand_masks_float.shape[1] == 0:
                all_extracted_strs.extend([""] * input_ids.size(0))
                continue

            batch_sel_indices: List[List[int]] = self.model.extract(
                input_ids, att_mask, cand_masks_float
            )

            for i in range(input_ids.size(0)):
                sel_indices_sample = batch_sel_indices[i]
                orig_cands_sample = cand_strings_batch[i]

                phrases_sample = [
                    orig_cands_sample[idx]
                    for idx in sel_indices_sample
                    if 0 <= idx < len(orig_cands_sample)
                    and orig_cands_sample[idx].strip()
                ]
                all_extracted_strs.append(", ".join(phrases_sample))

            del batch, input_ids, att_mask, cand_masks_float, batch_sel_indices
            cleanup_memory()

        pd.DataFrame({"extracted_present_kps": all_extracted_strs}).to_parquet(
            self.output_extracted_path, engine="pyarrow", index=False
        )
        self.logger.info(
            f"Extracted present KPs for '{self.split}' saved to: {self.output_extracted_path}"
        )

    @torch.no_grad()
    def generate(self):
        """
        Generates absent keyphrases for the dataset split.

        Uses the model's sequence generation capabilities. Decoded keyphrases,
        potentially separated by `self.custom_sep_token`, are cleaned and
        saved as comma-separated strings per document to a Parquet file.
        """
        if not self.model or not self.loader or not self.tokenizer:
            self.logger.error("Components not initialized for generation.")
            return
        self.logger.info(f"Starting absent KP generation for split '{self.split}'...")
        self.model.eval()
        all_gen_abs_kps: List[str] = []

        gen_kw = {
            "do_sample": True,
            # "num_beams": self.args.beam_size,
            "max_new_tokens": self.args.max_new_tokens,
            "no_repeat_ngram_size": 2,  #self.args.no_repeat_ngram_size,
            "repetition_penalty": 1.4,
            # "top_k": self.args.top_k if self.args.top_k > 0 else None,
            # "top_p": self.args.top_p,
            # "num_beam_groups": self.args.num_beam_groups
            # if self.args.num_beam_groups > 1
            # else 1,
            # "diversity_penalty": self.args.diversity_penalty
            # if self.args.num_beam_groups > 1
            # else 0.0,
            "early_stopping": True,
            # "pad_token_id": self.model.config.pad_token_id,
            # "eos_token_id": self.model.config.eos_token_id,
            # "decoder_start_token_id": self.model.config.decoder_start_token_id,
        }
        # if gen_kw["top_k"] is None:
        #     del gen_kw["top_k"]
        # if gen_kw["num_beam_groups"] <= 1:
        #     del gen_kw["num_beam_groups"]
        #     if "diversity_penalty" in gen_kw:
        #         del gen_kw["diversity_penalty"]

        for batch in tqdm(
            self.loader, desc=f"Generating Absent ({self.split})", ncols=100, leave=True
        ):
            src_ids = batch["src_input_ids"].to(self.args.device)
            att_mask = batch["attention_mask"].to(self.args.device)

            gen_ids = self.model.generate(
                input_ids=src_ids, attention_mask=att_mask, **gen_kw
            )
            decoded = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            cleaned = [
                ", ".join(
                    kp.strip() for kp in kps.split(self.custom_sep_token) if kp.strip()
                )
                for kps in decoded
            ]
            all_gen_abs_kps.extend(cleaned)
            del batch, src_ids, att_mask, gen_ids
            cleanup_memory()

        pd.DataFrame({"generated_absent_kps": all_gen_abs_kps}).to_parquet(
            self.output_generated_path, engine="pyarrow", index=False
        )
        self.logger.info(
            f"Generated absent KPs for '{self.split}' saved to: {self.output_generated_path}"
        )

    @torch.no_grad()
    def generate_candidates(self):
        """
        Generates multiple candidate absent keyphrases for each input document.

        This is used to create a pool of candidates for a subsequent ranking stage.
        Generated candidates are cleaned, made unique per document, sorted, and
        saved as comma-separated strings to a Parquet file.
        """
        if not self.model or not self.loader or not self.tokenizer:
            self.logger.error("Components not initialized for candidate generation.")
            return

        self.logger.info(
            f"Starting absent KP candidate generation for split '{self.split}'..."
        )
        self.model.eval()
        all_docs_cand_strs: List[str] = []
        gen_kw = {
            "do_sample": False,
            "num_beams": 10, #self.args.beam_size,
            "max_new_tokens": self.args.max_candidate_gen_length,
            "no_repeat_ngram_size": self.args.no_repeat_ngram_size,
            "num_return_sequences": 5,  #self.args.num_return_sequences,
            "early_stopping": True,
        }

        for batch in tqdm(
            self.loader,
            desc=f"Generating Absent Cands ({self.split})",
            ncols=100,
            leave=True,
        ):
            src_ids = batch["src_input_ids"].to(self.args.device)
            att_mask = batch["attention_mask"].to(self.args.device)
            cand_ids_flat = self.model.generate(
                input_ids=src_ids, attention_mask=att_mask, **gen_kw
            )
            decoded_flat = self.tokenizer.batch_decode(
                cand_ids_flat, skip_special_tokens=True
            )

            n_samples_batch = src_ids.size(0)
            for i in range(n_samples_batch):
                start_idx = i * self.args.num_return_sequences
                end_idx = (i + 1) * self.args.num_return_sequences
                sample_cands_raw = decoded_flat[start_idx:end_idx]
                unique_cleaned_cands = sorted(
                    list(
                        set(
                            kp.strip()
                            for kps_group in sample_cands_raw
                            for kp in kps_group.split(self.custom_sep_token)
                            if kp.strip()
                        )
                    )
                )
                all_docs_cand_strs.append(", ".join(unique_cleaned_cands))

            del batch, src_ids, att_mask, cand_ids_flat
            cleanup_memory()

        os.makedirs(os.path.dirname(self.output_generated_cands_path), exist_ok=True)
        pd.DataFrame({"absent_cands": all_docs_cand_strs}).to_parquet(
            self.output_generated_cands_path, engine="pyarrow", index=False
        )
        self.logger.info(
            f"Generated absent KP cands for '{self.split}' saved to: {self.output_generated_cands_path}"
        )


class RankerInference:
    """
    Handles inference for the RankerModel.

    Loads a trained RankerModel, its tokenizer, and the corresponding
    RankerDataset (which includes candidates generated by a GeneratorModel,
    identified by `args.prev_model`). It then performs ranking of these
    candidates and saves the results.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.
            Key arguments include `model_name_or_path` (for the RankerModel),
            `prev_model` (identifier for the GeneratorModel that produced candidates),
            data paths, and ranking parameters.
    """

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.split = getattr(args, "split", "test")
        self.logger = FileLogger.get_logger()

        self.trained_ranker_model_path = str(args.model_name_or_path).rstrip(" /\\")
        self.ranker_model_name_sanitized = os.path.basename(
            self.trained_ranker_model_path
        )

        self.tokenizer: Optional[PreTrainedTokenizerFast] = None
        self.model: Optional[RankerModel] = None
        self.loader: Optional[torch.utils.data.DataLoader] = None
        self.theta_ranking: float = args.theta

        gen_id_path = "unknown_generator"
        if args.prev_model:
            gen_id_path = os.path.basename(str(args.prev_model).rstrip(" /\\"))
        else:
            self.logger.warning(
                "args.prev_model (Generator ID/path) not set for RankerInference output paths. This is needed to locate candidate files."
            )

        self.output_ranked_dir = os.path.join(
            args.data_dir,
            args.dataset_name,
            "predictions",
            self.ranker_model_name_sanitized,
            f"from_generator_{gen_id_path}",
        )
        os.makedirs(self.output_ranked_dir, exist_ok=True)
        self.output_ranked_path = os.path.join(
            self.output_ranked_dir, f"{self.split}_ranked_absent_kps.parquet"
        )

        if not hasattr(args, "device") or not args.device:
            args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger.info(f"RankerInference using device: {args.device}")
        self._init_components_and_load_model()

    def _init_components_and_load_model(self):
        """
        Initializes tokenizer, RankerModel, and RankerDataset DataLoader.

        Loads the RankerModel and its tokenizer from `args.model_name_or_path`.
        The DataLoader uses RankerDataset, which requires `args.prev_model` to
        locate candidate files.

        Raises:
            FileNotFoundError: If the trained Ranker model path does not exist.
            Exception: If model or tokenizer loading fails.
        """
        self.logger.info(
            f"Loading Ranker model and tokenizer from: {self.trained_ranker_model_path}"
        )
        if not os.path.isdir(self.trained_ranker_model_path):
            self.logger.error(
                f"Trained Ranker model path not found: {self.trained_ranker_model_path}."
            )
            raise FileNotFoundError(
                f"Trained Ranker model path not found: {self.trained_ranker_model_path}"
            )

        try:
            temp_tokenizer_args = argparse.Namespace(**vars(self.args))
            temp_tokenizer_args.model_name_or_path = self.trained_ranker_model_path
            temp_tokenizer_args.tokenizer_name_or_path = self.trained_ranker_model_path
            self.tokenizer = TokenizerLoader(temp_tokenizer_args).load_tokenizer()

            self.model = RankerModel.from_pretrained(
                self.trained_ranker_model_path, tokenizer=self.tokenizer
            )
            self.model.to(self.args.device)
            self.model.eval()
            self.logger.info("RankerModel loaded successfully.")

            if hasattr(self.model.config, "theta"):
                self.theta_ranking = self.model.config.theta
                self.logger.info(
                    f"Using theta_ranking = {self.theta_ranking:.4f} from model config."
                )
            else:
                self.logger.info(
                    f"theta not found in ranker model config. Using args.theta = {self.args.theta:.4f} for ranking."
                )
        except Exception as e:
            self.logger.error(
                f"Failed to load Ranker model or tokenizer: {e}", exc_info=True
            )
            raise

        bs_attr = f"{self.split}_batch_size"
        bs_val = getattr(self.args, bs_attr, getattr(self.args, "valid_batch_size", 8))
        temp_loader_args = argparse.Namespace(**vars(self.args))
        setattr(temp_loader_args, "train_batch_size", bs_val)
        setattr(temp_loader_args, "valid_batch_size", bs_val)
        setattr(temp_loader_args, "test_batch_size", bs_val)
        self.loader = get_data_loader(temp_loader_args, self.tokenizer, self.split)

    @torch.no_grad()
    def rank(self):
        """
        Ranks candidate keyphrases for each document in the dataset split.

        Uses the loaded RankerModel. Ranking parameters (`theta`, `ranker_top_k`)
        are taken from the RankerModel's configuration. Results, including document
        IDs and their comma-separated ranked keyphrases, are saved to a Parquet file.
        """
        if not self.model or not self.loader or not self.tokenizer:
            self.logger.error("Ranker components not initialized.")
            return

        current_ranker_top_k = getattr(
            self.model.config, "ranker_top_k", getattr(self.args, "ranker_top_k", 10)
        )
        current_theta = getattr(self.model.config, "theta", self.args.theta)

        self.logger.info(
            f"Ranking for split '{self.split}' (theta={current_theta:.4f}, top_k={current_ranker_top_k})..."
        )
        self.model.eval()
        all_doc_ids: List[str] = []
        all_ranked_kps_strs: List[str] = []

        for batch in tqdm(
            self.loader, desc=f"Ranking ({self.split})", ncols=100, leave=True
        ):
            src_ids = batch["src_input_ids"].to(self.args.device)
            cand_ids = batch["candidate_ids"].to(self.args.device)
            cand_attn_mask = batch["candidate_attention_mask"].to(self.args.device)
            doc_ids_b = batch["doc_ids"]
            candidate_strings_batch = batch["candidate_strings_batch"]

            batch_selected_original_indices: List[List[int]] = self.model.rank(
                src_input_ids=src_ids,
                candidate_ids=cand_ids,
                candidate_attention_mask=cand_attn_mask,
            )

            batch_size = src_ids.size(0)
            for i in range(batch_size):
                sample_sel_indices = batch_selected_original_indices[i]
                sample_orig_cand_strings = candidate_strings_batch[i]
                selected_phrases_for_sample = [
                    sample_orig_cand_strings[orig_idx]
                    for orig_idx in sample_sel_indices
                    if 0 <= orig_idx < len(sample_orig_cand_strings)
                    and sample_orig_cand_strings[orig_idx].strip()
                ]
                all_ranked_kps_strs.append(", ".join(selected_phrases_for_sample))

            all_doc_ids.extend(doc_ids_b)
            del (
                batch,
                src_ids,
                cand_ids,
                batch_selected_original_indices,
                candidate_strings_batch,
                cand_attn_mask,  # Added missing variable to del
            )
            cleanup_memory()

        self._save_results(all_doc_ids, all_ranked_kps_strs)

    def _save_results(self, doc_ids: List[str], ranked_kps_list: List[str]):
        """
        Saves the ranking results to a Parquet file.

        Args:
            doc_ids (List[str]): List of document identifiers.
            ranked_kps_list (List[str]): List of comma-separated ranked keyphrases,
                                         corresponding to each document ID.
        """
        if len(doc_ids) != len(ranked_kps_list):
            self.logger.error(
                f"Length mismatch: doc_ids({len(doc_ids)}) vs ranked_kps({len(ranked_kps_list)}). Truncating."
            )
            min_len = min(len(doc_ids), len(ranked_kps_list))
            doc_ids, ranked_kps_list = doc_ids[:min_len], ranked_kps_list[:min_len]

        if not doc_ids:
            self.logger.info("No ranking results to save (doc_ids list is empty).")
            return

        pd.DataFrame(
            {"doc_id": doc_ids, "ranked_absent_kps": ranked_kps_list}
        ).to_parquet(self.output_ranked_path, engine="pyarrow", index=False)
        self.logger.info(
            f"Ranked KPs for '{self.split}' saved to: {self.output_ranked_path}"
        )
