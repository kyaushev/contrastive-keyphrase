import argparse
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional  # Added Dict, Any
import numpy as np
import pandas as pd
import pymorphy3
from tqdm import tqdm
import time

from src.logger import FileLogger


class Lemmatizer:
    """Optimized Russian lemmatization with caching."""

    _morph_analyzer: Optional[pymorphy3.MorphAnalyzer] = None

    def __init__(self):
        if Lemmatizer._morph_analyzer is None:
            try:
                Lemmatizer._morph_analyzer = pymorphy3.MorphAnalyzer()
                if (
                    FileLogger.is_inited()
                ):  # Log only if logger is set up by main script
                    FileLogger.get_logger().info(
                        "pymorphy3.MorphAnalyzer initialized for Lemmatizer."
                    )
            except Exception as e:
                if FileLogger.is_inited():
                    FileLogger.get_logger().error(
                        f"Failed to initialize pymorphy3.MorphAnalyzer: {e}",
                        exc_info=True,
                    )
                else:
                    print(f"Error initializing pymorphy3: {e}")
        self.morph = Lemmatizer._morph_analyzer
        # Basic regex for word tokenization (alphanumeric, Russian/English, allows hyphens)
        self.word_pattern = re.compile(
            r"(?:[а-яёa-z]+(?:[-–—][а-яёa-z]+)*)"
            r"|(?:[0-9]+(?:[-–—/.,][0-9]+)*)"
            r"|(?:[а-яёa-z0-9]+(?:[-–—][а-яёa-z0-9]+)*)",
            re.IGNORECASE,
        )

    @lru_cache(maxsize=128 * 1024)  # Increased cache size
    def lemmatize_word(self, word: str) -> str:
        """Get normal form for a single word with caching."""
        if not self.morph or not word:
            return word
        try:
            parsed = self.morph.parse(word)
            return parsed[0].normal_form if parsed else word
        except Exception:  # pylint: disable=broad-except
            # Log infrequent errors if logger is available
            return word  # Fallback to original word on error

    def lemmatize_phrase(
        self, phrase: str
    ) -> List[str]:  # Returns list of lemma strings
        """Process a phrase to a list of lemmatized tokens."""
        if not phrase:
            return []
        # Use word_pattern for tokenization consistent with dataset preprocessing
        words = self.word_pattern.findall(phrase.lower())
        return [self.lemmatize_word(w) for w in words if w]


class KeyphraseEvaluator:
    """
    Handles end-to-end evaluation of keyphrases from specified file paths.
    Assumes input files are line-by-line, with keyphrases separated by semicolons.
    """

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lemmatizer = Lemmatizer()
        self.logger = (
            FileLogger.get_logger()
        )  # Assumes logger is initialized by main script

        self._validate_args()  # Validate specific args needed by this evaluator
        self._init_metrics()

        # Configure output paths for evaluation results
        # Ensure test_output_dir exists
        Path(self.args.test_output_dir).mkdir(parents=True, exist_ok=True)
        base_output_name = (
            f"evaluation_results_{Path(self.args.pred_present_path).stem}"
        )
        self.output_parquet_path = (
            Path(self.args.test_output_dir) / f"{base_output_name}.parquet"
        )
        self.output_report_path = (
            Path(self.args.test_output_dir) / f"{base_output_name}.txt"
        )

        self.logger.info("KeyphraseEvaluator initialized. Results will be saved to:")
        self.logger.info(f"  - Parquet: {self.output_parquet_path}")
        self.logger.info(f"  - Report: {self.output_report_path}")

    def _validate_args(self):
        """Ensure required arguments and files exist for this specific evaluator."""
        required_eval_args = [
            "src_filepath",
            "trg_filepath",
            "pred_present_path",
            "pred_absent_path",
            "test_output_dir",
        ]
        missing_args = [
            arg
            for arg in required_eval_args
            if not hasattr(self.args, arg) or not getattr(self.args, arg)
        ]
        if missing_args:
            msg = f"Missing required arguments for KeyphraseEvaluator: {missing_args}"
            self.logger.error(msg)
            raise ValueError(msg)

        # File existence checks
        paths_to_check = {
            "Source text file": self.args.src_filepath,
            "Target keyphrases file": self.args.trg_filepath,
            "Predicted present keyphrases file": self.args.pred_present_path,
            "Predicted absent keyphrases file": self.args.pred_absent_path,
        }
        for desc, file_path_str in paths_to_check.items():
            file_path = Path(file_path_str)
            if not file_path.exists() or not file_path.is_file():
                msg = f"{desc} not found or is not a file: {file_path}"
                self.logger.error(msg)
                raise FileNotFoundError(msg)
        self.logger.info("All required input files for evaluation found.")

    def _init_metrics(self):
        """Initializes structures for storing metrics."""
        self.metrics_per_doc: Dict[str, Dict[str, List[float]]] = {
            "present": defaultdict(list),  # precision, recall, f1, matches per doc
            "absent": defaultdict(list),
            "overall": defaultdict(list),  # For combined P/R/F1 if needed
        }
        self.counts = {
            "documents_processed": 0,
            "predictions": {"total": 0, "present": 0, "absent": 0},
            "targets": {"total": 0, "present": 0, "absent": 0},
        }
        self.aggregate_metrics: Dict[str, Any] = {}  # Stores final aggregated results

    def run_evaluation(self):
        """Executes the full evaluation pipeline."""
        self.logger.info("Starting keyphrase evaluation...")
        try:
            # Assuming files are line-aligned
            with (
                open(self.args.src_filepath, "r", encoding="utf-8") as src_f,
                open(self.args.trg_filepath, "r", encoding="utf-8") as trg_f,
                open(self.args.pred_present_path, "r", encoding="utf-8") as pres_pred_f,
                open(self.args.pred_absent_path, "r", encoding="utf-8") as abs_pred_f,
            ):
                for doc_idx, (
                    src_line,
                    trg_line,
                    pres_pred_line,
                    abs_pred_line,
                ) in enumerate(
                    tqdm(
                        zip(src_f, trg_f, pres_pred_f, abs_pred_f),
                        desc="Evaluating Documents",
                        unit="doc",
                    )
                ):
                    self._process_document(
                        doc_idx,
                        src_line.strip(),
                        trg_line.strip(),
                        pres_pred_line.strip(),
                        abs_pred_line.strip(),
                    )

            self._calculate_aggregate_metrics()
            self._save_results()
            self.logger.info("Keyphrase evaluation completed successfully.")

        except Exception as e:  # pylint: disable=broad-except
            self.logger.error(f"Evaluation pipeline failed: {str(e)}", exc_info=True)
            raise  # Re-raise for awareness

    def _process_document(
        self,
        doc_idx: int,
        src_text: str,
        trg_kps_str: str,
        pred_present_str: str,
        pred_absent_str: str,
    ):
        """Processes a single document (line) and updates metrics."""
        self.counts["documents_processed"] += 1

        src_lemmas_list = self.lemmatizer.lemmatize_phrase(
            src_text
        )  # List of lemma strings

        # Process target keyphrases (list of lists of lemma strings)
        trg_kps_lemmatized = self._parse_keyphrase_string(trg_kps_str)

        # Process predicted keyphrases
        pred_present_kps_lemmatized = self._parse_keyphrase_string(pred_present_str)
        pred_absent_kps_lemmatized = self._parse_keyphrase_string(pred_absent_str)

        # Categorize TARGET keyphrases into present/absent based on source text
        # `trg_present_actual` are gold KPs that appear in src, `trg_absent_actual` do not.
        trg_present_actual, trg_absent_actual = self._categorize_kp_list(
            src_lemmas_list, trg_kps_lemmatized
        )

        # Update target counts (based on actual categorization from source)
        self.counts["targets"]["present"] += len(trg_present_actual)
        self.counts["targets"]["absent"] += len(trg_absent_actual)
        self.counts["targets"]["total"] += len(trg_present_actual) + len(
            trg_absent_actual
        )

        # Update prediction counts (based on how they were provided)
        self.counts["predictions"]["present"] += len(pred_present_kps_lemmatized)
        self.counts["predictions"]["absent"] += len(pred_absent_kps_lemmatized)
        self.counts["predictions"]["total"] += len(pred_present_kps_lemmatized) + len(
            pred_absent_kps_lemmatized
        )

        # --- Calculate metrics for PRESENT keyphrases ---
        # Predictions are `pred_present_kps_lemmatized`
        # Targets are `trg_present_actual`
        self._update_document_metrics_for_category(
            "present", trg_present_actual, pred_present_kps_lemmatized
        )

        # --- Calculate metrics for ABSENT keyphrases ---
        # Predictions are `pred_absent_kps_lemmatized`
        # Targets are `trg_absent_actual`
        self._update_document_metrics_for_category(
            "absent", trg_absent_actual, pred_absent_kps_lemmatized
        )

        # --- Calculate metrics for OVERALL keyphrases ---
        all_trg_kps = trg_present_actual + trg_absent_actual
        all_pred_kps = pred_present_kps_lemmatized + pred_absent_kps_lemmatized
        self._update_document_metrics_for_category("overall", all_trg_kps, all_pred_kps)

    def _parse_keyphrase_string(self, kp_string: str) -> List[List[str]]:
        """Converts a semicolon-separated keyphrase string to a list of lemmatized phrases (List[List[str]])."""
        if not kp_string:
            return []
        phrases = kp_string.split(";")
        lemmatized_phrases = []
        for p_str in phrases:
            p_str_clean = p_str.strip()
            if p_str_clean:
                lemmas = self.lemmatizer.lemmatize_phrase(p_str_clean)  # list of lemmas
                if lemmas:  # Only add if lemmatization results in non-empty list
                    lemmatized_phrases.append(lemmas)
        return lemmatized_phrases

    def _categorize_kp_list(
        self, src_lemmas_list: List[str], keyphrases_lemmatized: List[List[str]]
    ) -> Tuple[List[List[str]], List[List[str]]]:
        """Categorizes a list of lemmatized keyphrases into present/absent based on source text lemmas."""
        present_kps, absent_kps = [], []
        if not src_lemmas_list:  # If source is empty, all KPs are absent
            return [], keyphrases_lemmatized

        for kp_lemma_list in keyphrases_lemmatized:
            if not kp_lemma_list:
                continue  # Skip empty keyphrases
            if self._is_sublist(kp_lemma_list, src_lemmas_list):
                present_kps.append(kp_lemma_list)
            else:
                absent_kps.append(kp_lemma_list)
        return present_kps

    @staticmethod
    def _is_sublist(sub: List[str], main: List[str]) -> bool:
        """Checks if `sub` is a contiguous sublist of `main`."""
        if not sub:
            return True  # Empty sublist is always present
        if not main:
            return False
        len_sub, len_main = len(sub), len(main)
        if len_sub > len_main:
            return False
        for i in range(len_main - len_sub + 1):
            if main[i : i + len_sub] == sub:
                return True
        return False

    def _update_document_metrics_for_category(
        self,
        category_name: str,
        target_kps: List[List[str]],  # List of lemmatized phrases
        predicted_kps: List[List[str]],
    ):  # List of lemmatized phrases
        """Calculates P, R, F1 for a single document and category, updates self.metrics_per_doc."""
        # Exact matching of lemmatized phrases
        # Convert lists of lists to sets of tuples for efficient intersection
        target_set = {tuple(kp) for kp in target_kps if kp}
        predicted_set = {tuple(kp) for kp in predicted_kps if kp}

        num_matches = len(target_set.intersection(predicted_set))

        precision = (
            num_matches / len(predicted_set)
            if predicted_set
            else (1.0 if not target_set else 0.0)
        )
        recall = (
            num_matches / len(target_set)
            if target_set
            else (1.0 if not predicted_set else 0.0)
        )
        f1 = (
            (2 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        self.metrics_per_doc[category_name]["precision"].append(precision)
        self.metrics_per_doc[category_name]["recall"].append(recall)
        self.metrics_per_doc[category_name]["f1"].append(f1)
        self.metrics_per_doc[category_name]["matches"].append(float(num_matches))
        self.metrics_per_doc[category_name]["num_predicted"].append(
            float(len(predicted_set))
        )
        self.metrics_per_doc[category_name]["num_targets"].append(
            float(len(target_set))
        )

    def _calculate_aggregate_metrics(self):
        """Calculates final aggregated metrics (micro and macro averages)."""
        self.logger.info("Calculating aggregate metrics...")
        self.aggregate_metrics = {}

        for category, doc_metrics_dict in self.metrics_per_doc.items():
            if not doc_metrics_dict[
                "f1"
            ]:  # No documents processed for this category or no metrics recorded
                self.aggregate_metrics[category] = {
                    "macro_precision": 0.0,
                    "macro_recall": 0.0,
                    "macro_f1": 0.0,
                    "micro_precision": 0.0,
                    "micro_recall": 0.0,
                    "micro_f1": 0.0,
                    "total_matches": 0,
                    "total_predicted": 0,
                    "total_targets": 0,
                    "num_docs_with_targets": 0,
                    "num_docs_with_preds": 0,
                }
                continue

            # Macro averages (average of per-document scores)
            macro_p = (
                np.mean(doc_metrics_dict["precision"])
                if doc_metrics_dict["precision"]
                else 0.0
            )
            macro_r = (
                np.mean(doc_metrics_dict["recall"])
                if doc_metrics_dict["recall"]
                else 0.0
            )
            macro_f1 = (
                np.mean(doc_metrics_dict["f1"]) if doc_metrics_dict["f1"] else 0.0
            )

            # Micro averages (aggregate counts then calculate)
            total_matches = np.sum(doc_metrics_dict["matches"])
            total_predicted = np.sum(doc_metrics_dict["num_predicted"])
            total_targets = np.sum(doc_metrics_dict["num_targets"])

            micro_p = total_matches / total_predicted if total_predicted > 0 else 0.0
            micro_r = total_matches / total_targets if total_targets > 0 else 0.0
            micro_f1 = (
                (2 * micro_p * micro_r) / (micro_p + micro_r)
                if (micro_p + micro_r) > 0
                else 0.0
            )

            num_docs_with_targets = sum(
                1 for nt in doc_metrics_dict["num_targets"] if nt > 0
            )
            num_docs_with_preds = sum(
                1 for npred in doc_metrics_dict["num_predicted"] if npred > 0
            )

            self.aggregate_metrics[category] = {
                "macro_precision": float(macro_p),
                "macro_recall": float(macro_r),
                "macro_f1": float(macro_f1),
                "micro_precision": float(micro_p),
                "micro_recall": float(micro_r),
                "micro_f1": float(micro_f1),
                "total_matches": int(total_matches),
                "total_predicted": int(total_predicted),
                "total_targets": int(total_targets),
                "num_docs_with_targets": int(num_docs_with_targets),
                "num_docs_with_preds": int(num_docs_with_preds),
            }
        self.logger.info(f"Aggregate metrics: {self.aggregate_metrics}")

    def _save_results(self):
        """Saves evaluation results to Parquet and a human-readable text report."""
        self.logger.info(f"Saving evaluation results to {self.args.test_output_dir}...")

        # Save detailed aggregated metrics to Parquet
        # Create a DataFrame from the aggregate_metrics dictionary
        metrics_for_df = []
        for category, cat_metrics in self.aggregate_metrics.items():
            row = {"category": category, **cat_metrics}
            metrics_for_df.append(row)

        if metrics_for_df:
            results_df = pd.DataFrame(metrics_for_df)
            results_df.to_parquet(
                self.output_parquet_path, engine="pyarrow", index=False
            )
            self.logger.info(
                f"Aggregated metrics saved to Parquet: {self.output_parquet_path}"
            )
        else:
            self.logger.warning("No aggregate metrics to save to Parquet.")

        # Generate human-readable report
        report_lines = [
            "Keyphrase Evaluation Results",
            "============================",
            f"Evaluation run on: {time.strftime('%Y-%m-%d %H:%M:%S')}",  # type: ignore
            f"Source text file: {self.args.src_filepath}",
            f"Target keyphrases file: {self.args.trg_filepath}",
            f"Predicted present file: {self.args.pred_present_path}",
            f"Predicted absent file: {self.args.pred_absent_path}",
            f"\nDocuments processed: {self.counts['documents_processed']}",
            "\n--- Prediction Counts ---",
            f"Total predicted phrases: {self.counts['predictions']['total']}",
            f"  - Present predicted: {self.counts['predictions']['present']}",
            f"  - Absent predicted: {self.counts['predictions']['absent']}",
            "\n--- Target Counts (Actual from Source) ---",
            f"Total target phrases: {self.counts['targets']['total']}",
            f"  - Actual Present targets: {self.counts['targets']['present']}",
            f"  - Actual Absent targets: {self.counts['targets']['absent']}",
            "\n--- Aggregate Metrics ---",
        ]

        for category, cat_metrics in self.aggregate_metrics.items():
            report_lines.append(f"\nCategory: {category.upper()}")
            report_lines.append(
                f"  Macro F1: {cat_metrics['macro_f1']:.4f} "
                f"(P: {cat_metrics['macro_precision']:.4f}, R: {cat_metrics['macro_recall']:.4f})"
            )
            report_lines.append(
                f"  Micro F1: {cat_metrics['micro_f1']:.4f} "
                f"(P: {cat_metrics['micro_precision']:.4f}, R: {cat_metrics['micro_recall']:.4f})"
            )
            report_lines.append(f"  Total Matches: {cat_metrics['total_matches']}")
            report_lines.append(f"  Total Predicted: {cat_metrics['total_predicted']}")
            report_lines.append(f"  Total Targets: {cat_metrics['total_targets']}")
            report_lines.append(
                f"  Docs w/ Targets: {cat_metrics['num_docs_with_targets']}"
            )
            report_lines.append(
                f"  Docs w/ Preds: {cat_metrics['num_docs_with_preds']}"
            )

        try:
            with open(self.output_report_path, "w", encoding="utf-8") as f:
                f.write("\n".join(report_lines))
            self.logger.info(
                f"Human-readable report saved to: {self.output_report_path}"
            )
        except IOError as e:
            self.logger.error(
                f"Failed to write report to {self.output_report_path}: {e}"
            )


def get_evaluation_args() -> argparse.ArgumentParser:
    """Defines specific command-line arguments for the evaluation script."""
    parser = argparse.ArgumentParser(description="Keyphrase Evaluation Script")

    # Input files (line-by-line format)
    parser.add_argument(
        "--src_filepath",
        type=str,
        required=True,
        help="Path to the source text file (one document per line).",
    )
    parser.add_argument(
        "--trg_filepath",
        type=str,
        required=True,
        help="Path to the target keyphrases file (semicolon-separated KPs, one doc per line).",
    )
    parser.add_argument(
        "--pred_present_path",
        type=str,
        required=True,
        help="Path to predicted present keyphrases file (semicolon-separated).",
    )
    parser.add_argument(
        "--pred_absent_path",
        type=str,
        required=True,
        help="Path to predicted absent keyphrases file (semicolon-separated).",
    )

    # Output directory
    parser.add_argument(
        "--test_output_dir",
        type=str,
        required=True,
        help="Directory to save evaluation results (Parquet and TXT report).",
    )

    # Optional: Link to overall project args if some are needed (e.g. logger name components)
    # For now, keeping it simple. If other shared args are needed, they can be added.
    parser.add_argument(
        "--log_experiment_name_suffix",
        type=str,
        default="eval",
        help="Suffix for logger experiment name.",
    )

    return parser


if __name__ == "__main__":
    args = get_evaluation_args().parse_args()

    # Initialize logger for the evaluation script
    eval_log_name = f"keyphrase_evaluation_{args.log_experiment_name_suffix}"
    try:
        logger = FileLogger(eval_log_name).get_logger()
        logger.info("Evaluation script started.")
        logger.info(
            "Effective Evaluation Arguments:\n%s",
            "\n".join(f"  {k:<30}: {v}" for k, v in sorted(vars(args).items())),
        )

        evaluator = KeyphraseEvaluator(args)
        evaluator.run_evaluation()

    except FileNotFoundError as fnf_err:
        # Logger might not be initialized if FileLogger itself fails or args are bad
        print(f"ERROR: A required file was not found: {fnf_err}", file=sys.stderr)
        if FileLogger.is_inited():
            FileLogger.get_logger().error(
                f"File not found error: {fnf_err}", exc_info=True
            )
        sys.exit(1)
    except ValueError as val_err:  # For arg issues or critical data problems
        print(
            f"ERROR: A value error occurred during evaluation setup: {val_err}",
            file=sys.stderr,
        )
        if FileLogger.is_inited():
            FileLogger.get_logger().error(f"Value error: {val_err}", exc_info=True)
        sys.exit(1)
    except Exception as e:
        print(f"CRITICAL ERROR during evaluation: {e}", file=sys.stderr)
        if FileLogger.is_inited():
            FileLogger.get_logger().critical(
                "Unhandled exception in evaluate.py script.", exc_info=True
            )
        else:
            import traceback

            traceback.print_exc()
        sys.exit(1)
