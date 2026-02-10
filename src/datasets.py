import argparse
import os
import re
from typing import Dict, List, Optional, Tuple
import pandas as pd
import pymorphy3
import torch
from pandas import DataFrame
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast
from src.logger import FileLogger
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

try:
    from rutermextract import TermExtractor
except Exception:
    TermExtractor = None  # Optional dependency, required for candidate extraction


WORD_PATTERN = re.compile(
    r"(?:[а-яёa-z]+(?:[-–—][а-яёa-z]+)*)"
    r"|(?:[0-9]+(?:[-–—/.,][0-9]+)*)"
    r"|(?:[а-яёa-z0-9]+(?:[-–—][а-яёa-z0-9]+)*)",
    re.IGNORECASE,
)


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _split_phrases(value: object) -> List[str]:
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if isinstance(v, str) and v.strip()]
    if not isinstance(value, str):
        return []
    return [p.strip() for p in value.split(",") if p.strip()]


def safe_read_data(file_path: str, **read_kwargs) -> DataFrame:
    """
    Robust data reader with format detection and error recovery.

    Features:
    - Automatic file format detection (.parquet, .csv).
    - Chunked reading for large CSV files (if specified in read_kwargs).
    - Encoding detection (default UTF-8 for CSV).
    - Basic schema validation (checks for empty data).

    Args:
        file_path (str): Path to the input file.
        **read_kwargs: Additional arguments for pandas read functions
                       (e.g., `chunksize` for CSVs).

    Returns:
        DataFrame: Loaded and validated pandas DataFrame.

    Raises:
        FileNotFoundError: If the input file does not exist.
        ValueError: For unsupported file formats or if data parsing fails critically.
        RuntimeError: For other unexpected errors during data loading.
    """
    logger = FileLogger.get_logger()
    try:
        if not os.path.isfile(file_path):
            logger.error(f"File not found: {file_path}")
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()
        if ext not in [".parquet", ".csv"]:
            logger.error(f"Unsupported file format: {ext}. Supported: .parquet, .csv")
            raise ValueError(
                f"Unsupported file format: {ext}. Supported: .parquet, .csv"
            )

        defaults = {
            ".parquet": {"engine": "pyarrow", "dtype_backend": "numpy_nullable"},
            ".csv": {"encoding": "utf-8", "low_memory": False, "on_bad_lines": "warn"},
        }
        params = {**defaults.get(ext, {}), **read_kwargs}

        logger.info(
            f"Reading data from {file_path} with extension {ext} and params {params}"
        )
        if ext == ".parquet":
            df = pd.read_parquet(file_path, **params)
        else:  # .csv
            df = pd.read_csv(file_path, **params)

        if df.empty:
            logger.warning(
                f"Empty dataset loaded from {file_path}. Proceeding with empty DataFrame."
            )
        return df

    except pd.errors.EmptyDataError:
        logger.warning(
            f"Empty file encountered: {file_path}. Returning empty DataFrame."
        )
        return pd.DataFrame()
    except (pd.errors.ParserError, UnicodeDecodeError) as e:  # Added UnicodeDecodeError
        logger.error(f"Data parsing/decoding error in {file_path}: {str(e)}")
        raise ValueError(
            f"Data parsing/decoding failed for {file_path}: {str(e)}"
        ) from e
    except Exception as e:
        logger.critical(
            f"Unexpected error reading {file_path}: {str(e)}", exc_info=True
        )
        raise RuntimeError(
            f"Data loading failed unexpectedly for {file_path}: {str(e)}"
        ) from e


def _get_words_with_spans(text: str) -> List[Tuple[str, int, int]]:
    """Extract words with spans from text while preserving punctuation in the source."""
    if not isinstance(text, str) or not text:
        return []
    words = []
    for match in WORD_PATTERN.finditer(text):
        start = match.start()
        # Allow a single leading whitespace char to match tokenizer offsets
        if start > 0 and text[start - 1].isspace():
            start -= 1
        words.append((match.group(), start, match.end()))
    return words


def _align_subwords(
    offsets: List[Tuple[int, int]],
    words_with_spans: List[Tuple[str, int, int]],
    text: str,
) -> List[Tuple[int, int]]:
    """Align subword tokens to original word spans.

    This function maps subword tokens (from `offsets`) to the original words
    (from `words_with_spans`) they belong to based on character offsets. It returns
    a list of token-level spans (start_token_index, end_token_index) for each word.

    Args:
        offsets (List[Tuple[int, int]]): A list of (start_char, end_char) offsets
            for each subword token. Special tokens (e.g., BOS, EOS) usually have (0,0)
            offsets and are skipped.
        words_with_spans (List[Tuple[str, int, int]]): A list of
            (word_string, word_char_start, word_char_end) tuples.

    Returns:
        List[Tuple[int, int]]: A list where each element is a tuple
            (token_start_idx, token_end_idx) representing the span of subword tokens
            corresponding to each word in `words_with_spans`. Indices are relative
            to the `offsets` list. Dummy spans (0,0) are returned for words that
            could not be mapped, though this should ideally be an error condition.

    Raises:
        ValueError: If a token cannot be mapped to any word, if a token's
            character span crosses word boundaries, or if a word is not
            covered by any token.
    """
    logger = FileLogger.get_logger()

    word_spans: list[None] = [None] * len(words_with_spans)
    current_word_idx = 0

    def _is_non_word_segment(segment: str) -> bool:
        return re.search(r"[0-9A-Za-zА-Яа-яЁё]", segment) is None

    for token_idx, (token_s, token_e) in enumerate(offsets):
        if token_s == token_e:
            continue  # Skip special tokens

        # Advance to current word
        while (
            current_word_idx < len(words_with_spans)
            and token_s >= words_with_spans[current_word_idx][2]
        ):
            current_word_idx += 1

        if current_word_idx >= len(words_with_spans):
            # Likely trailing punctuation after the last word; skip.
            continue

        word, word_s, word_e = words_with_spans[current_word_idx]
        if token_e <= word_s:
            # Token is before the next word (e.g., punctuation), skip.
            continue
        # Allow leading/trailing punctuation or whitespace inside the token span
        if token_s < word_s:
            if _is_non_word_segment(text[token_s:word_s]):
                token_s = word_s
            else:
                raise ValueError(
                    f"Token [{token_s}-{token_e}] crosses word boundaries "
                    f"({word_s}-{word_e})"
                )
        if token_e > word_e:
            if _is_non_word_segment(text[word_e:token_e]):
                token_e = word_e
            else:
                raise ValueError(
                    f"Token [{token_s}-{token_e}] crosses word boundaries "
                    f"({word_s}-{word_e})"
                )
        if token_s < word_s or token_e > word_e:
            raise ValueError(
                f"Token [{token_s}-{token_e}] crosses word boundaries "
                f"({word_s}-{word_e})"
            )
            # continue  # Allow soft alignment

        if word_spans[current_word_idx] is None:
            word_spans[current_word_idx] = (token_idx, token_idx + 1)
        else:
            start, _ = word_spans[current_word_idx]
            word_spans[current_word_idx] = (start, token_idx + 1)

    # Verify all words have spans
    for idx, span in enumerate(word_spans):
        if span is None:
            raise ValueError(f"Word '{words_with_spans[0]}' has no tokens")

    for i, span in enumerate(word_spans):
        if span == (None, None):
            word = words_with_spans[i][0]
            logger.warning(f"Word '{word}' has no tokens")

    # Fill None spans with (0,0) as dummy
    return [(s, e) if (s and e) else (0, 0) for s, e in word_spans]


def visualize_keyphrase_masks(
    dataset: "BaseDataset", sample_idx: int = 0, split: str = "train"
) -> None:
    """
    Visualizes tokenized text with candidate keyphrase masks highlighted.

    Args:
        dataset: An initialized BaseDataset instance (e.g., GeneratorDataset)
                 that has a `processed_df`.
        sample_idx (int): Index of the example from `dataset.processed_df` to visualize.
        split (str): A string identifier for the dataset split (e.g., 'train', 'valid')
                     used for labeling the output.
    """
    logger = FileLogger.get_logger()
    if (
        not hasattr(dataset, "processed_df")
        or dataset.processed_df is None
        or dataset.processed_df.empty
    ):
        logger.warning(
            f"Dataset for split '{split}' has no processed_df or is empty. Cannot visualize sample {sample_idx}."
        )
        print(
            f"Dataset for split {split} has no processed_df or is empty. Cannot visualize."
        )
        return
    if not (0 <= sample_idx < len(dataset.processed_df)):
        logger.warning(
            f"Sample index {sample_idx} is out of bounds for dataset of length {len(dataset.processed_df)}."
        )
        print(
            f"Sample index {sample_idx} is out of bounds for dataset of length {len(dataset.processed_df)}."
        )
        return

    if not hasattr(dataset, "processed_df"):
        raise ValueError("Dataset missing processed_df attribute")

    example = dataset.processed_df.iloc[sample_idx].to_dict()
    tokenizer = dataset.tokenizer

    # Convert token IDs back to tokens
    tokens = tokenizer.convert_ids_to_tokens(example["src_input_ids"])

    # Create highlighted text with candidates
    highlighted = []
    for i, token in enumerate(tokens):
        in_candidate = any(
            start <= i < end for start, end in example["candidate_masks"]
        )
        highlighted.append(f"\033[91m{token}\033[0m" if in_candidate else token)

    # Print results
    print("=" * 80)
    print(f"Example {sample_idx} | Split: {split}")
    print("-" * 80)
    print("\033[1mOriginal text:\033[0m")
    print(example["text"][:500] + ("..." if len(example["text"]) > 500 else ""))

    print("\n\033[1mTokenized text with candidate spans (red):\033[0m")
    print(" ".join(highlighted))

    print("\n\033[1mCandidate keyphrases:\033[0m")
    for idx, ((start, end), label) in enumerate(
        zip(example["candidate_masks"], example["present_labels"])
    ):
        phrase = tokenizer.convert_tokens_to_string(tokens[start:end])
        status = "PRESENT" if label == 1 else "candidate"
        print(f"{idx + 1:02d} [{status.upper()}]: {phrase}")

    if "target_ids" in example:
        decoded_target = tokenizer.decode(
            example["target_ids"], skip_special_tokens=False
        )
        print(f"\n\033[1mGenerated target:\033[0m {decoded_target}")
    print("=" * 80 + "\n")


class LemmatizationMixin:
    """
    Mixin providing lemmatization functionality using pymorphy3.

    This mixin initializes a pymorphy3.MorphAnalyzer instance once per class
    (shared among all instances of subclasses) and provides methods to lemmatize
    single words and multi-word phrases. It includes basic error handling for
    lemmatization failures.
    """

    _morph_analyzer: Optional[pymorphy3.MorphAnalyzer] = None

    def __init__(self):
        """Initialize lemmatization analyzer if not already initialized."""
        self.logger = FileLogger.get_logger()  # Assumes logger is already initialized
        if LemmatizationMixin._morph_analyzer is None:
            try:
                LemmatizationMixin._morph_analyzer = pymorphy3.MorphAnalyzer()
                self.logger.info(
                    "pymorphy3.MorphAnalyzer initialized for LemmatizationMixin."
                )
            except Exception as e:
                self.logger.error(
                    f"Failed to initialize pymorphy3.MorphAnalyzer: {e}", exc_info=True
                )
                # Allow to proceed without analyzer, methods will gracefully handle its absence
        self.morph = LemmatizationMixin._morph_analyzer

    def _lemmatize_phrase(self, phrase: str) -> str:
        """
        Lemmatizes a multi-word phrase while preserving word order.

        Args:
            phrase (str): Input phrase string (words separated by spaces).

        Returns:
            str: Lemmatized phrase. Returns original phrase on error or if analyzer is unavailable.
                 Returns an empty string if the input phrase is empty or whitespace only.
        """
        if not self.morph:
            self.logger.warning(
                "MorphAnalyzer not available, returning original phrase."
            )
            return phrase
        if not isinstance(phrase, str) or not phrase.strip():
            return ""
        try:
            # Tokenize with WORD_PATTERN to ignore punctuation
            words = WORD_PATTERN.findall(phrase.lower())
            lemmatized_words = [self._lemmatize_word(w) for w in words if w]
            return " ".join(lemmatized_words)
        except Exception as e:
            self.logger.error(f"Lemmatization failed for phrase '{phrase}': {str(e)}")
            return phrase  # Return original phrase on error

    def _lemmatize_word(self, word: str) -> str:
        """
        Lemmatizes a single word.

        Args:
            word (str): Input word string.

        Returns:
            str: Normalized (lemma) form of the word. Returns original word on error,
                 if word is empty, or if analyzer is unavailable.
        """
        if not self.morph:
            # Warning for analyzer unavailability handled in _lemmatize_phrase or at init
            return word
        if not word:  # Handles empty string case
            return ""
        try:
            # pymorphy3 parse returns a list of possible parses, take the first (most probable)
            parsed_word = self.morph.parse(word)
            if parsed_word:
                return parsed_word[0].normal_form
            return word  # Return original if parse is empty
        except Exception as e:
            # This might catch issues with specific words
            self.logger.warning(f"Lemmatization failed for word '{word}': {str(e)}")
            return word  # Return original word on error


class BaseDataset(Dataset, LemmatizationMixin):
    """
    Abstract base dataset class with parallel processing and caching.

    Provides core functionalities for data loading, preprocessing, and caching.
    Subclasses must implement specific data handling logic.

    Key Features:
    - Loads raw data from Parquet or CSV files.
    - Applies row-wise processing, potentially in parallel using multiprocessing.
    - Caches processed data to disk (Parquet format) to speed up subsequent runs.
    - Includes lemmatization capabilities via `LemmatizationMixin`.

    Subclasses must implement:
    - `_load_raw_data()`: To load data from the source file specified by `input_data_path`.
    - `_validate_cache_columns()`: To check if a loaded cache file has the required columns.
    - `_process_row(row: Dict) -> Optional[Dict]`: To process a single row of raw data.
    - `_validate_processed_data()`: To perform custom validation on the fully processed DataFrame.
    - `collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]`: To prepare batches for model input.

    Args:
        args (argparse.Namespace): Command-line arguments or a namespace object
                                   containing configuration (data paths, caching options, etc.).
        tokenizer (PreTrainedTokenizerFast): Hugging Face tokenizer.
        split (str): The dataset split to load (e.g., "train", "valid", "test").
    """

    def __init__(
        self, args: argparse.Namespace, tokenizer: PreTrainedTokenizerFast, split: str
    ):
        self.args = args
        self.tokenizer = tokenizer
        self.split = split
        self.logger = FileLogger.get_logger()
        LemmatizationMixin.__init__(self)  # Initialize lemmatizer

        self.num_workers = 0
        if getattr(args, "num_workers", 0) > 0:
            max_cpus = cpu_count() if cpu_count() is not None else 1
            self.num_workers = min(args.num_workers, max_cpus)

        self.processed_df: Optional[pd.DataFrame] = None

        # Construct cache path
        # Sanitize model/tokenizer name for use in path
        path_identifier_name = getattr(
            args,
            "model_name_or_path",
            getattr(args, "tokenizer_name_or_path", "unknown_model"),
        )
        cache_key_identifier = os.path.basename(str(path_identifier_name).rstrip(" /"))
        cache_key_identifier = cache_key_identifier.split('_', 1)[-1].rsplit('_', 1)[0]
        self.cache_path = os.path.join(
            self.args.loader_cache_dir,
            cache_key_identifier,
            self.args.dataset_name,
            f"{self.split}.parquet",
        )

        # Construct input data path
        # Assumes raw data is named like {split}_raw_data.parquet or {split}_raw_data.csv
        # Try parquet first, then csv if parquet not found
        base_input_path = os.path.join(
            self.args.data_dir, self.args.dataset_name, f"{self.split}_raw_data"
        )
        if os.path.exists(base_input_path + ".parquet"):
            self.input_data_path = base_input_path + ".parquet"
        elif os.path.exists(base_input_path + ".csv"):
            self.input_data_path = base_input_path + ".csv"
        else:
            err_msg = (
                f"Raw data file not found for split '{self.split}'. "
                f"Checked for '{base_input_path}.parquet' and '{base_input_path}.csv'."
            )
            self.logger.error(err_msg)
            raise FileNotFoundError(err_msg)

        self._validate_split()

        try:
            self.raw_df = self._load_raw_data()  # Implemented by subclass
            self._load_or_process_data()
        except Exception as e:
            self.logger.critical(
                f"Dataset initialization for {self.__class__.__name__} (split: '{self.split}') failed: {str(e)}",
                exc_info=True,
            )
            raise

    def __len__(self) -> int:
        """
        Returns:
            int: The number of examples in the processed dataset.
        """
        return len(self.processed_df) if self.processed_df is not None else 0

    def __getitem__(self, idx: int) -> Dict:
        """
        Retrieves a single processed example from the dataset.

        Args:
            idx (int): The index of the example to retrieve.

        Returns:
            Dict: A dictionary representing the processed example.

        Raises:
            IndexError: If the index is out of bounds.
        """
        if self.processed_df is None or not (0 <= idx < len(self.processed_df)):
            raise IndexError(
                f"Index {idx} out of bounds for processed_df "
                f"(len: {len(self.processed_df) if self.processed_df is not None else 'None'})."
            )
        return self.processed_df.iloc[idx].to_dict()

    def _validate_split(self) -> None:
        """
        Validates if the provided split name is one of 'train', 'valid', or 'test'.

        Raises:
            ValueError: If the split name is invalid.
        """
        valid_splits = {"train", "valid", "test"}
        if self.split not in valid_splits:
            self.logger.error(
                f"Invalid dataset split '{self.split}'. Must be one of {valid_splits}."
            )
            raise ValueError(
                f"Invalid split '{self.split}'. Must be one of {valid_splits}"
            )

    def _load_raw_data(self) -> pd.DataFrame:
        """
        Loads raw data from the source file. Must be implemented by subclasses.

        Returns:
            pd.DataFrame: The loaded raw data.
        """
        raise NotImplementedError("Subclasses must implement _load_raw_data.")

    def _load_or_process_data(self) -> None:
        """Manages loading data from cache or processing it if cache is invalid/missing."""
        if not hasattr(self, "raw_df") or self.raw_df.empty:
            self.logger.warning(
                f"Raw DataFrame for split '{self.split}' is empty. Processed data will also be empty."
            )
            self.processed_df = pd.DataFrame()
            return  # Allow empty processed_df if raw_df is empty

        if not self._try_load_cache():
            self.logger.info(
                f"Cache not loaded or invalid for split '{self.split}'. Starting processing."
            )
            self._process_dataset()
            self._validate_processed_data()  # Implemented by subclass
            self._save_cache()

        if self.processed_df is None or self.processed_df.empty:
            self.logger.warning(
                f"Processed DataFrame for split '{self.split}' is empty after load/process step."
            )

    def _try_load_cache(self) -> bool:
        """
        Attempts to load processed data from a cache file.

        Returns:
            bool: True if data was successfully loaded from cache and is valid, False otherwise.
        """
        if getattr(self.args, "force_data_loader", False):
            self.logger.info(
                f"Force reprocessing data for split '{self.split}' due to --force_data_loader."
            )
            return False

        if not self.cache_path or not os.path.exists(self.cache_path):
            self.logger.info(
                f"Cache file not found at '{self.cache_path}' for split '{self.split}'. Will reprocess."
            )
            return False

        try:
            self.logger.info(
                f"Attempting to load cached data from '{self.cache_path}' for split '{self.split}'."
            )
            cached_df = safe_read_data(self.cache_path)
            if cached_df.empty:
                self.logger.warning(
                    f"Loaded empty DataFrame from cache '{self.cache_path}'. Reprocessing."
                )
                return False

            self.processed_df = cached_df  # Temporarily assign to check columns
            if self._validate_cache_columns():  # Implemented by subclass
                self.logger.info(
                    f"Successfully loaded and validated cached data from '{self.cache_path}'."
                )
                return True
            else:
                self.logger.warning(
                    f"Cache columns validation failed for '{self.cache_path}'. Reprocessing."
                )
                self.processed_df = None  # Invalidate if columns are wrong
                return False
        except Exception as e:
            self.logger.warning(
                f"Failed to load or validate cache from '{self.cache_path}': {e}",
                exc_info=True,
            )
            self.processed_df = None
            return False

    def _validate_cache_columns(self) -> bool:
        """
        Checks if the cached DataFrame contains all required columns. Must be implemented by subclasses.

        Returns:
            bool: True if the cache is valid, False otherwise.
        """
        raise NotImplementedError("Subclasses must implement _validate_cache_columns.")

    def _process_dataset(self) -> None:
        """Processes the raw dataset, potentially in parallel."""
        if self.raw_df.empty:
            self.logger.info(
                f"Raw_df is empty for split '{self.split}'. Skipping processing."
            )
            self.processed_df = pd.DataFrame()
            return

        self.logger.info(
            f"Processing {len(self.raw_df)} examples for split '{self.split}' "
            f"using {self.num_workers} workers."
        )
        # Convert DataFrame rows to list of dicts for Pool.imap_unordered
        # Add original index to each row dict to restore order later
        rows_to_process = [
            dict(row, **{"_original_index": i}) for i, row in self.raw_df.iterrows()
        ]

        results = []
        if 0 < self.num_workers < len(rows_to_process):  # Only use pool if beneficial
            # Calculate chunksize to balance overhead and parallelism
            # A larger chunksize reduces inter-process communication overhead.
            # A smaller chunksize might provide better load balancing for heterogeneous tasks.
            chunksize = max(
                1, len(rows_to_process) // (self.num_workers * 100)
            )  # Heuristic
            chunksize = min(
                chunksize, 100
            )  # Cap chunksize to avoid memory issues with large chunks

            with Pool(processes=self.num_workers) as pool:
                results = list(
                    tqdm(
                        pool.imap_unordered(
                            self._process_row_wrapper,
                            rows_to_process,
                            chunksize=chunksize,
                        ),
                        total=len(rows_to_process),
                        desc=f"Processing {self.__class__.__name__} ({self.split})",
                        leave=True,
                    )
                )
        else:  # Single-threaded processing (num_workers=0 or too few items)
            self.logger.info(f"Processing {self.split} dataset in a single thread.")
            for row_dict in tqdm(
                rows_to_process,
                desc=f"Processing {self.__class__.__name__} ({self.split}) (single-thread)",
            ):
                results.append(self._process_row_wrapper(row_dict))

        # Filter out None results (failed rows) and restore order
        valid_results = sorted(
            [r for r in results if r is not None], key=lambda x: x[0]
        )  # Sort by _original_index

        num_failed = len(rows_to_process) - len(valid_results)
        if num_failed > 0:
            self.logger.warning(
                f"{num_failed} out of {len(rows_to_process)} rows failed processing for split '{self.split}'."
            )

        if valid_results:
            processed_records = [
                r[1] for r in valid_results
            ]  # Extract processed row dicts
            self.processed_df = pd.DataFrame(processed_records)
        else:
            self.processed_df = pd.DataFrame()

        self.logger.info(
            f"Processing for split '{self.split}' complete. "
            f"Successfully processed {len(self.processed_df)}/{len(self.raw_df)} examples."
        )

    def _process_row_wrapper(
        self, row_dict_with_index: dict
    ) -> Optional[Tuple[int, Dict]]:
        """
        Wrapper for `_process_row` to handle original indexing and exceptions in multiprocessing.

        Args:
            row_dict_with_index (dict): A dictionary representing a row from the raw DataFrame,
                                 augmented with an '_original_index' key.

        Returns:
            Optional[Tuple[int, Dict]]: A tuple (original_index, processed_row_dict) if successful,
            None otherwise (if the input row_dict was malformed or processing failed critically).
            The `processed_row_dict` itself can be None if `_process_row` determines the row
            should be skipped.
        """
        original_idx = row_dict_with_index.pop(
            "_original_index"
        )  # Extract and remove original index
        try:
            processed_row = self._process_row(
                row_dict_with_index
            )  # Pass the actual row data
            return (original_idx, processed_row) if processed_row is not None else None
        except Exception as e:
            self.logger.error(
                f"Error processing row with original_index {original_idx} for split '{self.split}': {str(e)}",
                exc_info=False,  # Set to True for full traceback in logs, False for concise error
            )
            return None  # Indicates failure for this row

    def _process_row(self, row: Dict) -> Optional[Dict]:
        """
        Processes a single row of data. Must be implemented by subclasses.

        Args:
            row (Dict): A dictionary representing a single raw data row.

        Returns:
            Optional[Dict]: A dictionary representing the processed row, or None if processing fails or row should be skipped.
        """
        raise NotImplementedError("Subclasses must implement _process_row.")

    def _validate_processed_data(self) -> None:
        """Validates the integrity of the processed DataFrame. Must be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _validate_processed_data.")

    def _save_cache(self) -> None:
        """Saves the processed DataFrame to a Parquet cache file."""
        if not self.cache_path:
            self.logger.info("Cache path not set. Skipping saving cache.")
            return
        if self.processed_df is None or self.processed_df.empty:
            self.logger.info(
                f"Processed DataFrame for split '{self.split}' is empty. Skipping saving cache to '{self.cache_path}'."
            )
            # Remove old cache file if it exists and is now superseded by an empty df
            if os.path.exists(self.cache_path):
                os.remove(self.cache_path)
                self.logger.info(f"Removed obsolete cache file: {self.cache_path}")
            return

        try:
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            self.processed_df.to_parquet(self.cache_path, engine="pyarrow", index=False)
            self.logger.info(
                f"Saved processed data for split '{self.split}' to cache: '{self.cache_path}'."
            )
        except Exception as e:
            self.logger.error(
                f"Failed to save cache for split '{self.split}' to '{self.cache_path}': {e}",
                exc_info=True,
            )

    def collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Collates a list of processed examples into a batch. Must be implemented by subclasses.

        Args:
            batch (List[Dict]): A list of processed examples (dictionaries).

        Returns:
            Dict[str, torch.Tensor]: A dictionary where keys are feature names and values are batched tensors.
        """
        raise NotImplementedError("Subclasses must implement collate_fn.")


class GeneratorDataset(BaseDataset):
    """
    Dataset processor for sequence-to-sequence keyphrase generation tasks.

    Handles preprocessing of text data for both present (extractive) and absent
    (abstractive) keyphrase generation. It includes lemmatization for matching
    present keyphrases, tokenization, word-aware truncation, and construction
    of model inputs and targets.

    Input data (e.g., from a Parquet/CSV file) is expected to have columns like
    'abstract' (source text), 'present' (gold present keyphrases, comma-separated),
    'present_cands' (candidate phrases for extraction, comma-separated), and
    'absent' (gold absent keyphrases, comma-separated).

    Output items are dictionaries ready for the `collate_fn` to batch, containing
    token IDs, attention masks, candidate masks, labels, etc.
    """

    def __init__(
        self, args: argparse.Namespace, tokenizer: PreTrainedTokenizerFast, split: str
    ):
        self.required_input_columns = {"abstract"}  # Core requirement
        # Optional input columns, presence affects processing
        self.optional_input_columns = {"present", "present_cands", "absent"}

        self.required_output_columns = {
            "text",
            "src_input_ids",
            "attention_mask",
            "target_ids",
            "candidate_masks",
            "present_labels",
            "candidate_strings",
        }

        self.bos_token = getattr(args, "custom_bos_token", tokenizer.bos_token) or "<s>"
        self.sep_token = (
            getattr(args, "custom_sep_token", tokenizer.sep_token) or "<sep>"
        )
        self.eos_token = tokenizer.eos_token or "</s>"

        self._term_extractor = None
        self._term_extractor_warned = False

        super().__init__(
            args, tokenizer, split
        )  # Calls _load_raw_data, _load_or_process_data

        if len(self) > 0 and self.args.stage == "generation":
            try:
                self.logger.info(
                    f"Visualizing a sample from GeneratorDataset (split: {self.split})..."
                )
                visualize_keyphrase_masks(self, sample_idx=0, split=self.split)
            except Exception as e:
                self.logger.warning(
                    f"Failed to visualize dataset sample: {e}", exc_info=True
                )

    def _load_raw_data(self) -> pd.DataFrame:
        """
        Loads and performs initial validation on raw data for GeneratorDataset.

        Returns:
            pd.DataFrame: The loaded and minimally validated raw DataFrame.

        Raises:
            IOError: If data reading fails.
            ValueError: If required columns are missing.
        """
        self.logger.info(
            f"Loading raw data for GeneratorDataset (split: '{self.split}') from: {self.input_data_path}"
        )
        try:
            df = safe_read_data(self.input_data_path)
        except Exception as e:
            self.logger.critical(
                f"Raw data loading failed for GeneratorDataset: {str(e)}", exc_info=True
            )
            raise IOError(
                f"Failed to read input data from {self.input_data_path}"
            ) from e

        if missing_core_cols := self.required_input_columns - set(df.columns):
            err_msg = f"Missing required core columns in {self.input_data_path}: {missing_core_cols}"
            self.logger.error(err_msg)
            raise ValueError(err_msg)

        # Ensure optional columns exist, fill with empty string if not
        for col in self.optional_input_columns:
            if col not in df.columns:
                self.logger.warning(
                    f"Optional column '{col}' not found in raw data. Will use empty strings."
                )
                df[col] = ""  # Initialize with empty string to avoid KeyErrors later

        return self._preprocess_raw_df(df)

    def _preprocess_raw_df(self, df: DataFrame) -> DataFrame:
        """
        Cleans text fields in the raw DataFrame (abstract, present, absent, candidates).

        Args:
            df (DataFrame): The raw DataFrame to preprocess.

        Returns:
            DataFrame: The DataFrame with cleaned text fields.
        """
        self.logger.info(
            f"Preprocessing raw DataFrame for GeneratorDataset (split: '{self.split}')."
        )

        def clean_text_field(text: str) -> str:
            if not isinstance(text, str):
                return ""
            return _normalize_whitespace(text)

        def clean_keyphrase_field(kp_str: str) -> str:  # Expects comma-separated string
            phrases = _split_phrases(kp_str)
            cleaned_phrases = []
            for p in phrases:
                p_clean = _normalize_whitespace(p.lower())
                if p_clean:
                    cleaned_phrases.append(p_clean)
            return ", ".join(cleaned_phrases)  # Join back with comma and space

        df["abstract"] = df["abstract"].apply(
            lambda x: clean_text_field(x) if pd.notnull(x) else ""
        )

        for col in self.optional_input_columns:  # present, present_cands, absent
            if (
                col in df
            ):  # Check if column exists after initialization in _load_raw_data
                df[col] = df[col].apply(
                    lambda x: clean_keyphrase_field(x) if pd.notnull(x) else ""
                )
        return df

    def _get_term_extractor(self):
        if TermExtractor is None:
            if not self._term_extractor_warned:
                self.logger.warning(
                    "rutermextract is not available. Present candidate extraction will be skipped."
                )
                self._term_extractor_warned = True
            return None
        if self._term_extractor is None:
            try:
                self._term_extractor = TermExtractor()
            except Exception as e:
                self.logger.warning(
                    f"Failed to initialize TermExtractor: {e}", exc_info=True
                )
                self._term_extractor = None
        return self._term_extractor

    def _extract_candidates_from_text(self, text: str) -> List[str]:
        if not isinstance(text, str) or not text.strip():
            return []
        extractor = self._get_term_extractor()
        if extractor is None:
            return []
        candidates: List[str] = []
        try:
            for term in extractor(text):
                if isinstance(term, str):
                    cand = term
                elif hasattr(term, "text") and isinstance(term.text, str):
                    cand = term.text
                elif hasattr(term, "normalized") and isinstance(term.normalized, str):
                    cand = term.normalized
                else:
                    cand = str(term)
                cand = _normalize_whitespace(cand.strip())
                if cand:
                    candidates.append(cand)
        except Exception as e:
            self.logger.warning(
                f"Candidate extraction failed for text: {e}", exc_info=True
            )
            return []
        return candidates

    def _validate_cache_columns(self) -> bool:
        """
        Validates that the cached DataFrame contains all required output columns for GeneratorDataset.

        Returns:
            bool: True if all required columns are present, False otherwise.
        """
        if self.processed_df is None:
            return False
        return self.required_output_columns.issubset(self.processed_df.columns)

    def _process_row(self, row_dict: Dict) -> Optional[Dict]:
        """
        Processes a single data row into a format suitable for the GeneratorModel.

        Args:
            row_dict (Dict): A dictionary representing a single raw data row.
                             Expected keys: 'abstract', and optionally 'present',
                             'present_cands', 'absent'.

        Returns:
            Optional[Dict]: A dictionary containing processed features, or None if processing fails.
                Features include: 'text', 'src_input_ids', 'attention_mask', 'spans',
                'word_lemmas', 'tokens', 'candidate_masks', 'present_labels',
                'candidate_strings', 'not_found_present', 'target_ids', 'target_mask'.
        """
        try:
            abstract_text = row_dict.get("abstract", "")
            _idx = row_dict.get("_original_index", "N/A")  # For logging
            if (
                not abstract_text.strip()
            ):  # Check if abstract is empty or only whitespace
                self.logger.debug(
                    f"Row {row_dict.get('_original_index', 'N/A')} has empty abstract. Skipping."
                )
                return None

            # Process abstract text (tokenization, alignment)
            abstract_data = self._process_abstract(abstract_text)
            if not abstract_data:
                self.logger.debug(
                    f"Failed to process abstract for row {row_dict.get('_original_index', 'N/A')}. Skipping."
                )
                return None

            # Process present keyphrases and candidates
            present_data = self._get_present_data(
                row_dict, abstract_data, abstract_text
            )
            # If no valid candidate masks, present_data might be minimal.
            # Extraction head needs at least one candidate mask, even if dummy.
            if not present_data or not present_data.get("candidate_masks"):
                present_data["candidate_masks"] = [(0, 0)]
                present_data["present_labels"] = [0]
                present_data["candidate_strings"] = [""]
                present_data["not_found_present"] = []

            # Ensure present_labels matches candidate_masks length
            if not (
                len(present_data["candidate_masks"])
                == len(present_data["present_labels"])
                == len(present_data["candidate_strings"])
            ):
                self.logger.error(
                    f"Mismatch in lengths for row {_idx}: "
                    f"masks({len(present_data['candidate_masks'])}), "
                    f"labels({len(present_data['present_labels'])}), "
                    f"strings({len(present_data['candidate_strings'])}). Attempting to align."
                )
                # Ensure labels match masks.
                len_masks = len(present_data["candidate_masks"])
                present_data["present_labels"] = (
                    present_data["present_labels"] + [0] * len_masks
                )[:len_masks]
                present_data["candidate_strings"] = (
                    present_data["candidate_strings"] + [""] * len_masks
                )[:len_masks]

            # Prepare target for absent keyphrase generation
            # Combine 'absent' field with any 'present' keyphrases that were not found in the abstract
            not_found_present_str = ""
            if self.split != "test" and present_data.get("not_found_present"):
                not_found_present_str = ", ".join(
                    filter(None, present_data["not_found_present"])
                )

            absent_input_str = row_dict.get("absent", "")
            combined_absent_target_str = absent_input_str
            if not_found_present_str:
                combined_absent_target_str = (
                    f"{combined_absent_target_str}, {not_found_present_str}".strip(", ")
                )

            absent_data = self._process_absent(
                combined_absent_target_str
            )  # Creates target_ids
            if not absent_data:  # Should always return something due to EOS for test, or BOS/EOS for train
                self.logger.warning(
                    f"Processing absent data returned None for row {row_dict.get('_original_index', 'N/A')}. Defaulting to EOS."
                )
                absent_data = {
                    "target_ids": [self.tokenizer.eos_token_id or 0],
                    "target_mask": [1],
                }

            return {
                "text": abstract_text,  # Original abstract for reference
                **abstract_data,  # src_input_ids, attention_mask, spans, word_lemmas, tokens
                **present_data,  # candidate_masks, present_labels, not_found_present, candidate_strings
                **absent_data,  # target_ids, target_mask
            }

        except Exception as e:
            row_id = row_dict.get("_original_index", "UNKNOWN_ID")
            self.logger.error(
                f"Row processing failed for row_id {row_id}: {str(e)}. Rows: {row_dict.keys()}",
                exc_info=True,
            )
            return None

    def _process_abstract(self, text: str) -> Optional[Dict]:
        """
        Tokenizes and processes abstract text, aligning words to tokens.

        Args:
            text (str): The abstract text to process.

        Returns:
            Optional[Dict]: A dictionary with processed abstract data:
                - 'src_input_ids', 'attention_mask'
                - 'spans': Token spans for each word.
                - 'word_lemmas': Lemmatized words.
                - 'tokens': Token strings.
                Returns None if processing fails.
        """
        # 1. Get words and their character spans from the raw text
        words_with_spans = _get_words_with_spans(text)
        if not words_with_spans:
            self.logger.debug(
                "Text has no words after _get_words_with_spans. Skipping."
            )
            return None

        # 2. Truncate words_with_char_spans if their tokenized version would exceed max_seq_length
        # This considers that tokenization might expand the sequence length.
        # Special tokens (BOS/EOS) will be added later, so account for them.
        truncated_words = self._truncate_to_word_boundary(text, words_with_spans)
        if not truncated_words:
            self.logger.debug(
                "Text could not be truncated to fit max_seq_length. Skipping."
            )
            return None

        last_word = truncated_words[-1]
        text_to_tokenize = text[: last_word[2]]  # Truncate to last word boundary

        # 3. Tokenize the (potentially truncated) text
        tokenized_output = self.tokenizer(
            text_to_tokenize,
            truncation=True,  # Should already be handled by _truncate_to_word_boundary
            max_length=self.args.max_seq_length
            - 2,  # max_length set here is a safeguard
            return_offsets_mapping=True,
            add_special_tokens=False,  # Add BOS/EOS manually
        )

        # 4. Add BOS and EOS tokens
        bos_id = self.tokenizer.convert_tokens_to_ids(self.bos_token)
        eos_id = self.tokenizer.eos_token_id

        # Handle if tokenizer returns list for single token IDs
        if isinstance(bos_id, list):
            bos_id = bos_id[0] if bos_id else self.tokenizer.unk_token_id
        if isinstance(eos_id, list):
            eos_id = eos_id[0] if eos_id else self.tokenizer.unk_token_id
        if bos_id is None:
            bos_id = self.tokenizer.unk_token_id or 0
        if eos_id is None:
            eos_id = self.tokenizer.unk_token_id or 0

        src_input_ids = [bos_id] + tokenized_output["input_ids"] + [eos_id]
        attention_mask = [1] * len(src_input_ids)
        offsets = [(0, 0)] + tokenized_output["offset_mapping"] + [(0, 0)]

        # 5. Align subword tokens to the (truncated) words using character spans
        try:
            # Use truncated_words_with_char_spans for alignment
            word_to_token_spans = _align_subwords(
                offsets, truncated_words, text_to_tokenize
            )
        except ValueError as e:
            self.logger.warning(
                f"Subword to word alignment failed for text '{text_to_tokenize[:50]}...': {e}"
            )
            return None  # Cannot proceed without valid alignment

        return {
            "src_input_ids": src_input_ids,
            "attention_mask": attention_mask,
            "spans": word_to_token_spans,  # List of (start_token_idx, end_token_idx) for each word
            "word_lemmas": [
                self._lemmatize_phrase(w[0].strip()) for w in truncated_words
            ],
            "tokens": self.tokenizer.convert_ids_to_tokens(src_input_ids),
        }

    def _truncate_to_word_boundary(
        self, text: str, words: List[Tuple[str, int, int]]
    ) -> List[Tuple[str, int, int]]:
        """
        Truncate a list of words (with character spans) to fit within the model's
        maximum sequence length, preserving word boundaries.

        Args:
            words (List[Tuple[str, int, int]]): List of (word_string, start_char_offset, end_char_offset) tuples.

        Returns:
            List[Tuple[str, int, int]]: The sublist of words that fits the token budget.
                                        Returns an empty list if no words fit.
        """
        max_length = self.args.max_seq_length - 2  # BOS/EOS allowance
        for i in range(len(words), 0, -1):
            truncated_text = text[: words[i - 1][2]]
            tokenized = self.tokenizer(
                truncated_text, add_special_tokens=False, return_offsets_mapping=False
            )
            if len(tokenized["input_ids"]) <= max_length:
                return words[:i]
        return []  # Edge case: no words fit

    def _get_present_data(
        self, row_dict: Dict, abstract_data: Dict, abstract_text: str
    ) -> Dict:
        """
        Processes present keyphrases and candidate keyphrases from the row data.

        Args:
            row_dict (Dict): The raw data row dictionary.
            abstract_data (Dict): Processed abstract data from `_process_abstract`.

        Returns:
            Dict: A dictionary containing processed present keyphrase data:
                'candidate_masks', 'present_labels', 'candidate_strings', 'not_found_present'.
        """
        present_str = row_dict.get("present", "") if self.split != "test" else ""
        candidates_str = row_dict.get("present_cands", "")

        processed_present_data = self._process_present(
            present_str=present_str,
            candidates_str=candidates_str,
            abstract_processed_data=abstract_data,
            abstract_text=abstract_text,
        )

        if self.split == "test":
            # For test split, labels are not ground truth, so set to 0 or ignore.
            num_cand_masks = len(processed_present_data.get("candidate_masks", []))
            processed_present_data["present_labels"] = [0] * num_cand_masks

        return processed_present_data

    def _process_present(
        self,
        present_str: str,
        candidates_str: str,
        abstract_processed_data: Dict,
        abstract_text: str,
    ) -> Dict:
        """
        Identifies candidate keyphrases in the abstract and labels them if they are gold 'present' keyphrases.

        Args:
            present_str (str): Comma-separated string of gold present keyphrases.
            candidates_str (str): Comma-separated string of additional candidate phrases.
            abstract_processed_data (Dict): Dictionary containing 'word_lemmas' and 'spans'
                                           (token spans for words) from the processed abstract.

        Returns:
            Dict: A dictionary with:
                - 'candidate_masks' (List[Tuple[int, int]]): Token spans for each candidate.
                - 'present_labels' (List[int]): Binary labels for candidates.
                - 'candidate_strings' (List[str]): Original strings of candidates.
                - 'not_found_present' (List[str]): Gold present keyphrases not found.
        """
        # Lemmatized words and their token spans from the abstract
        abstract_word_lemmas = abstract_processed_data["word_lemmas"]
        abstract_word_token_spans = abstract_processed_data[
            "spans"
        ]  # token-level spans for words

        default_empty_result = {
            "candidate_masks": [(0, 0)],
            "present_labels": [0],
            "candidate_strings": [""],
            "not_found_present": _split_phrases(present_str) if present_str else [],
        }

        # If abstract is empty or has no words/lemmas/spans, no candidates can be found.
        if not abstract_word_lemmas or not abstract_word_token_spans:
            # self.logger.warning("There is no words/lemmas/spans, candidates. Not skipped.")
            return default_empty_result

        candidates_list = _split_phrases(candidates_str)
        if not candidates_list:
            candidates_list = self._extract_candidates_from_text(abstract_text)

        # Prepare gold present phrases (lemmatized)
        gold_present_lemmas_set = {
            self._lemmatize_phrase(p) for p in _split_phrases(present_str)
        }

        # Prepare all unique candidate strings to search for (from both 'present' and 'present_cands')
        # These are kept as original strings for now for matching, will be lemmatized for search.
        unique_candidate_strings_to_find = set()
        if present_str:
            unique_candidate_strings_to_find.update(_split_phrases(present_str))
        if candidates_list:
            unique_candidate_strings_to_find.update(candidates_list)

        if not unique_candidate_strings_to_find:
            # self.logger.warning("Empty present candidates. Not skipped.")
            return default_empty_result

        found_candidate_masks = []
        found_candidate_labels = []
        found_candidate_original_strings: List[
            str
        ] = []  # Store original candidate strings
        not_found_gold_in_abstract_lemmas = set(gold_present_lemmas_set)

        for cand_orig_str in sorted(list(unique_candidate_strings_to_find)):
            cand_lemma_phrase = self._lemmatize_phrase(cand_orig_str)
            cand_lemmas = cand_lemma_phrase.split() if cand_lemma_phrase else []
            if not cand_lemmas:
                continue  # Skip empty candidates

            # Search for this lemmatized candidate in the lemmatized abstract
            for i in range(len(abstract_word_lemmas) - len(cand_lemmas) + 1):
                # Check if the sequence of abstract word lemmas matches the candidate lemmas
                if abstract_word_lemmas[i : i + len(cand_lemmas)] == cand_lemmas:
                    # Match found. Determine token span.
                    # abstract_word_token_spans[j] = (start_token_idx_for_word_j, end_token_idx_for_word_j)
                    # Start token index is from the first word of the match
                    first_word_match_start_token_idx = abstract_word_token_spans[i][0]
                    # End token index is from the last word of the match
                    last_word_match_idx_in_abstract = i + len(cand_lemmas) - 1
                    last_word_match_end_token_idx = abstract_word_token_spans[
                        last_word_match_idx_in_abstract
                    ][1]
                    # Ensure valid span (start < end)
                    if first_word_match_start_token_idx < last_word_match_end_token_idx:
                        found_candidate_masks.append(
                            (
                                first_word_match_start_token_idx,
                                last_word_match_end_token_idx,
                            )
                        )
                        found_candidate_original_strings.append(
                            cand_orig_str
                        )  # Store original string
                        # Determine label: 1 if this candidate (lemmatized) is in the gold set
                        is_gold_phrase = cand_lemma_phrase in gold_present_lemmas_set
                        found_candidate_labels.append(1 if is_gold_phrase else 0)
                        if (
                            is_gold_phrase
                            and cand_lemma_phrase in not_found_gold_in_abstract_lemmas
                        ):
                            not_found_gold_in_abstract_lemmas.remove(
                                cand_lemma_phrase
                            )
                        break  # Assuming we take the first occurrence of a candidate in the abstract.

            # If a unique candidate string was not found as a sequence in the abstract:
            # It won't be added to found_candidate_masks or found_candidate_labels.
            # If it was a gold phrase, it remains in not_found_gold_phrases_in_abstract (if not already removed by another alias that was found).

        if (
            not found_candidate_masks
        ):  # No candidates were successfully found and masked
            return default_empty_result

        return {
            "candidate_masks": found_candidate_masks,
            "present_labels": found_candidate_labels,
            "candidate_strings": found_candidate_original_strings,
            "not_found_present": list(not_found_gold_in_abstract_lemmas),
        }

    def _process_absent(self, absent_phrases_str: str) -> Dict:
        """
        Processes absent keyphrases into a target token sequence for generation.

        The target sequence is formatted as: BOS phrase1 SEP phrase2 SEP ... EOS.
        For the 'test' split, only a minimal EOS sequence is returned.

        Args:
            absent_phrases_str (str): A comma-separated string of absent keyphrases.

        Returns:
            Dict: A dictionary containing:
                - 'target_ids' (List[int]): Token IDs for the target sequence.
                - 'target_mask' (List[int]): Attention mask for the target sequence.
        """
        if self.split == "test":
            # For test split, target is not used for training loss.
            # Return a minimal valid sequence (e.g., just EOS).
            eos_id_val = (
                self.tokenizer.eos_token_id
                if self.tokenizer.eos_token_id is not None
                else (self.tokenizer.unk_token_id or 0)
            )
            return {"target_ids": [eos_id_val], "target_mask": [1]}

        phrases = _split_phrases(absent_phrases_str)

        target_tokens_list = [self.bos_token]  # Start with BOS

        # Max length for target sequence (e.g. self.args.max_seq_length or a specific target_max_length arg)
        # Using self.args.max_seq_length for target as well for now.
        max_len_for_target = self.args.max_seq_length

        for i, phrase_str in enumerate(phrases):
            phrase_tokens = self.tokenizer.tokenize(phrase_str)

            # Check if adding this phrase (and a following SEP/EOS) exceeds max length
            # Need to account for current tokens, new phrase tokens, and one more special token (SEP or EOS)
            if len(target_tokens_list) + len(phrase_tokens) + 1 > max_len_for_target:
                self.logger.debug(
                    f"Target sequence truncated for absent phrases due to max_length {max_len_for_target}."
                )
                break  # Stop adding phrases if limit exceeded

            target_tokens_list.extend(phrase_tokens)

            if i < len(phrases) - 1:  # If not the last phrase, add SEP
                target_tokens_list.append(self.sep_token)

        # Ensure sequence ends with EOS
        if target_tokens_list[-1] == self.sep_token:  # Replace last SEP with EOS
            target_tokens_list[-1] = self.eos_token
        elif target_tokens_list[-1] != self.eos_token:
            if len(target_tokens_list) < max_len_for_target:  # Append EOS if space
                target_tokens_list.append(self.eos_token)
            else:  # No space, replace last token with EOS
                target_tokens_list[-1] = self.eos_token

        target_ids = self.tokenizer.convert_tokens_to_ids(target_tokens_list)

        return {"target_ids": target_ids, "target_mask": [1] * len(target_ids)}

    def _validate_processed_data(self) -> None:
        """
        Validates integrity of the processed DataFrame for GeneratorDataset.

        Raises:
            ValueError: If required columns are missing or if candidate masks and labels have mismatched lengths.
        """
        self.logger.info(
            f"Validating processed data for GeneratorDataset (split: '{self.split}')..."
        )
        if self.processed_df is None or self.processed_df.empty:
            self.logger.warning(
                f"Processed DataFrame for GeneratorDataset ({self.split}) is empty. No validation performed."
            )
            return

        missing_cols = self.required_output_columns - set(self.processed_df.columns)
        if missing_cols:
            err_msg = f"Processed data for GeneratorDataset ({self.split}) is missing required columns: {missing_cols}"
            self.logger.error(err_msg)
            raise ValueError(err_msg)

        # Check consistency between candidate_masks and present_labels lengths
        if (
            "candidate_masks" in self.processed_df.columns
            and "present_labels" in self.processed_df.columns
        ):
            mismatched_rows = self.processed_df.apply(
                lambda row: len(row["candidate_masks"]) != len(row["present_labels"]),
                axis=1,
            )
            if mismatched_rows.any():
                num_mismatched = mismatched_rows.sum()
                self.logger.error(
                    f"Found {num_mismatched} rows with mismatch between lengths of 'candidate_masks' and "
                    f"'present_labels' in GeneratorDataset ({self.split}). This can cause issues in collation."
                )
                # Rely on collate_fn to handle or log further.
        self.logger.info("Processed data validation successful.")

    def collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Collates a list of processed examples into a batch for the GeneratorModel.

        Args:
            batch (List[Dict]): A list of dictionaries, where each dictionary is a
                                processed example from `_process_row`.

        Returns:
            Dict[str, torch.Tensor]: A dictionary of batched tensors:
                - 'src_input_ids', 'attention_mask': For source text.
                - 'labels': For target sequence generation (decoder target IDs).
                - 'candidate_masks': Binary masks for candidate token spans.
                - 'present_labels': Labels (0/1) for these candidates.
                - 'candidate_strings_batch': Original strings of candidates.
        """
        pad_token_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else 0
        )

        # Max lengths for padding
        max_src_len = max(len(ex["src_input_ids"]) for ex in batch) if batch else 0
        max_trg_len = max(len(ex["target_ids"]) for ex in batch) if batch else 0

        max_num_candidates = 0
        if batch:
            # Max number of candidates (masks, labels, strings should align)
            # Using candidate_masks length as the reference, as per earlier logic.
            candidate_lengths = [len(ex.get("candidate_masks", [])) for ex in batch]
            if any(cl > 0 for cl in candidate_lengths):
                max_num_candidates = max(candidate_lengths)

            # If no sample has candidates, or all have dummy [(0,0)], max_num_candidates might be 1 due to dummy.
            # If all are truly empty lists, max_num_candidates would be 0.
            # The default of 1 ensures tensors are (batch_size, 1, ...) to avoid issues with 0-dim.
            if max_num_candidates == 0:
                max_num_candidates = 1

        # Initialize batched tensors
        batched_src_input_ids = torch.full(
            (len(batch), max_src_len), pad_token_id, dtype=torch.long
        )
        batched_attention_mask = torch.zeros(
            (len(batch), max_src_len), dtype=torch.long
        )
        # Labels for seq2seq model generation loss, -100 for ignored padding tokens
        batched_labels = torch.full((len(batch), max_trg_len), -100, dtype=torch.long)
        # For extraction head:
        # candidate_masks: (batch, max_num_candidates, max_src_len) - binary mask for token spans
        batched_candidate_masks = torch.zeros(
            (len(batch), max_num_candidates, max_src_len), dtype=torch.float  # float for possible soft masks later
        )
        # present_labels: (batch, max_num_candidates) - 0/1 labels for candidates
        batched_present_labels = torch.full(
            (len(batch), max_num_candidates), -100, dtype=torch.long  # -100 for padding/ignored
        )
        batch_candidate_strings: List[List[str]] = []

        for i, ex in enumerate(batch):
            # Source sequence
            src_len = len(ex["src_input_ids"])
            batched_src_input_ids[i, :src_len] = torch.tensor(
                ex["src_input_ids"], dtype=torch.long
            )
            batched_attention_mask[i, :src_len] = torch.tensor(
                ex["attention_mask"], dtype=torch.long
            )

            # Target sequence (for generation loss)
            trg_len = len(ex["target_ids"])
            batched_labels[i, :trg_len] = torch.tensor(
                ex["target_ids"], dtype=torch.long
            )

            # Candidate spans and labels (for extraction loss)
            current_candidate_masks = ex.get("candidate_masks", [])
            current_present_labels = ex.get("present_labels", [])
            # Ensure current_candidate_strings is a Python list for robust concatenation
            current_candidate_strings = list(ex.get("candidate_strings", []))
            # num_cands_in_ex based on masks, assuming alignment from _process_row
            num_cands_in_ex = len(current_candidate_masks)

            # Pad candidate_strings for this example to max_num_candidates
            # This logic correctly pads/truncates the list of strings.
            padded_candidate_strings_for_item = (
                                                        current_candidate_strings + [""] * max_num_candidates
                                                )[:max_num_candidates]
            batch_candidate_strings.append(padded_candidate_strings_for_item)

            if num_cands_in_ex > 0:
                # Only process if there are actual candidates (or a dummy one if max_num_candidates=1 from default)
                for j, (start_tok, end_tok) in enumerate(current_candidate_masks):
                    if j < max_num_candidates:  # Ensure not to exceed pre-allocated tensor dim
                        # Ensure start < end and within bounds [0, max_src_len)
                        # Clamping end_tok to max_src_len handles spans extending beyond padded length.
                        # Valid span check is crucial if (0,0) dummy masks are possible
                        if start_tok < end_tok and start_tok < max_src_len:  # Basic validity
                            valid_start = min(start_tok, max_src_len - 1)  # Clamp start to be safe
                            valid_end = min(end_tok, max_src_len)  # Clamp end

                            if valid_start < valid_end:  # Final check after clamping
                                batched_candidate_masks[i, j, valid_start:valid_end] = 1.0

                # Present labels for these candidates
                num_labels_to_fill = min(len(current_present_labels), max_num_candidates)
                if num_labels_to_fill > 0:
                    batched_present_labels[i, :num_labels_to_fill] = torch.tensor(
                        current_present_labels[:num_labels_to_fill], dtype=torch.long
                    )
            # If num_cands_in_ex is 0 (and max_num_candidates became 1):
            # The loops for masks/labels won't run.
            # batched_candidate_masks[i,0,:] remains 0.
            # batched_present_labels[i,0] remains -100. This is correct.

        return {
            "src_input_ids": batched_src_input_ids,
            "attention_mask": batched_attention_mask,
            "labels": batched_labels,  # For seq2seq generation loss
            "candidate_masks": batched_candidate_masks,  # For extraction head loss
            "present_labels": batched_present_labels,  # For extraction head loss
            "candidate_strings_batch": batch_candidate_strings,  # Original strings as is
        }


class RankerDataset(BaseDataset):
    """
    Dataset for keyphrase ranking tasks.

    Combines original abstracts with generated candidate keyphrases (typically from
    a GeneratorModel). It prepares data for a RankerModel, which learns to score
    and rank these candidates against the source abstract.

    Input data involves:
    - Original data file: containing 'abstract' and gold 'absent' keyphrases.
    - Generated candidates file: containing 'absent_cands' (candidates generated
      by a previous model, often formatted as `<sep>`-separated groups of
      comma-separated phrases).

    Output items are dictionaries for the RankerModel's `collate_fn`, including
    tokenized abstract, tokenized candidates, and labels indicating if a candidate
    matches a gold absent keyphrase.
    """

    def __init__(
        self,
        args: argparse.Namespace,
        tokenizer: PreTrainedTokenizerFast,
        split: str = "train",
    ):
        self.required_input_columns = {"abstract", "absent"}  # From original data
        self.required_input_generated_columns = {
            "absent_cands"
        }  # From generated candidates file
        self.required_output_columns = {
            "src_input_ids",
            "candidate_ids",
            "cand_labels",
            "doc_id",
        }

        self.pad_token_id = (
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        )

        # Determine path to generated candidates file
        if (
            not args.prev_model
        ):  # prev_model here is the Generator model that produced candidates
            err_msg = (
                "RankerDataset requires --prev_model argument to identify the "
                "Generator model whose candidates are to be ranked."
            )
            self.logger.error(err_msg)
            raise ValueError(err_msg)

        generator_model_identifier = os.path.basename(str(args.prev_model).rstrip(" /"))
        # Path for RankerDataset to find: {split}_{generator_model_id}_absent_cands.parquet
        # This name is constructed in GeneratorInference.generate_candidates
        self.input_generated_path = os.path.join(
            args.data_dir,
            args.dataset_name,
            "predictions",  # Subdirectory for all predictions
            generator_model_identifier,  # Predictions specifically from this model
            f"{split}_absent_cands.parquet",
        )
        self.logger.info(
            f"RankerDataset expects generated candidates for split '{split}' at: {self.input_generated_path}"
        )

        self.max_seq_length = getattr(args, "max_seq_length", 256)

        self.ranker_input_prefix = getattr(
            args, "ranker_prefix", ""
        )  # e.g. "categorize: "
        if self.ranker_input_prefix and not self.ranker_input_prefix.endswith(" "):
            self.ranker_input_prefix += " "  # Ensure space after prefix

        super().__init__(args, tokenizer, split)

    def _load_raw_data(self) -> pd.DataFrame:
        """
        Loads and merges original data with generated candidate keyphrases for RankerDataset.

        Returns:
            pd.DataFrame: The merged DataFrame containing abstracts, gold absent keyphrases,
                          and generated candidate keyphrases.

        Raises:
            FileNotFoundError: If the generated candidates file is not found.
            IOError: If data reading fails for either original or generated data.
            ValueError: If required columns are missing or if data is empty where not expected.
        """
        self.logger.info(
            f"Loading raw data for RankerDataset (split: '{self.split}').\n"
            f"  Original data from: {self.input_data_path}\n"
            f"  Generated candidates from: {self.input_generated_path}"
        )
        try:
            original_df = safe_read_data(self.input_data_path)
            if not os.path.exists(self.input_generated_path):
                err_msg = (
                    f"Generated candidates file not found: {self.input_generated_path}. "
                    "Ensure GeneratorInference.generate_candidates has run and saved with this naming convention."
                )
                self.logger.error(err_msg)
                raise FileNotFoundError(err_msg)
            generated_df = safe_read_data(self.input_generated_path)
        except Exception as e:
            self.logger.critical(
                f"Data loading failed for RankerDataset ({self.split}): {str(e)}",
                exc_info=True,
            )
            raise IOError(
                f"Failed to read input data for RankerDataset ({self.split})"
            ) from e

        if original_df.empty and generated_df.empty:
            self.logger.warning(
                f"Both original and generated dataframes are empty for RankerDataset ({self.split})."
            )
            return pd.DataFrame()
        if original_df.empty:
            self.logger.error(
                f"Original data ({self.input_data_path}) is empty. Cannot proceed with RankerDataset."
            )
            raise ValueError("Original data is empty for RankerDataset.")
        if generated_df.empty:
            self.logger.error(
                f"Generated candidates data ({self.input_generated_path}) is empty. Cannot proceed with RankerDataset."
            )
            raise ValueError("Generated candidates data is empty for RankerDataset.")

        # Validate columns
        if missing_orig := self.required_input_columns - set(original_df.columns):
            raise ValueError(
                f"Missing columns in original data ({self.input_data_path}): {missing_orig}"
            )
        if missing_gen := self.required_input_generated_columns - set(
            generated_df.columns
        ):
            raise ValueError(
                f"Missing columns in generated data ({self.input_generated_path}): {missing_gen}"
            )

        # Ensure consistent length for merging (row-wise correspondence is assumed)
        if len(original_df) != len(generated_df):
            self.logger.warning(
                f"Length mismatch: original_df ({len(original_df)}) vs generated_df ({len(generated_df)}). "
                f"Taking the minimum length: {min(len(original_df), len(generated_df))} for merging."
            )
            min_len = min(len(original_df), len(generated_df))
            original_df = original_df.head(min_len)
            generated_df = generated_df.head(min_len).reset_index(
                drop=True
            )  # Reset index for concat
            original_df = original_df.reset_index(drop=True)

        # Concatenate required columns.
        # Not safety, maybe try join on index.
        df = pd.concat(
            [
                original_df[list(self.required_input_columns)],
                generated_df[list(self.required_input_generated_columns)],
            ],
            axis=1,
        )

        return self._preprocess_raw_df(df)

    def _preprocess_raw_df(self, df: DataFrame) -> DataFrame:
        """
        Cleans text fields in the merged DataFrame for the Ranker.

        Args:
            df (DataFrame): The merged DataFrame to preprocess.

        Returns:
            DataFrame: The DataFrame with cleaned 'abstract', 'absent' (gold),
                       and 'absent_cands' (generated candidates) fields. Also ensures 'doc_id' exists.
        """
        self.logger.info(
            f"Preprocessing raw DataFrame for RankerDataset (split: '{self.split}')."
        )

        def clean_text_field(text: str) -> str:  # For abstract
            if not isinstance(text, str):
                return ""
            return _normalize_whitespace(text)

        def clean_phrases_str(phrases_str: str) -> str:
            if not isinstance(phrases_str, str):
                return ""
            phrases_list = _split_phrases(phrases_str)
            cleaned_phrases = []
            for phrase in phrases_list:
                cleaned_phrase_text = _normalize_whitespace(phrase.lower())
                if cleaned_phrase_text:
                    cleaned_phrases.append(cleaned_phrase_text)
            return ", ".join(cleaned_phrases)

        df["abstract"] = df["abstract"].apply(
            lambda x: clean_text_field(x) if pd.notnull(x) else ""
        )
        df["absent"] = df["absent"].apply(
            lambda x: clean_phrases_str(x) if pd.notnull(x) else ""
        )
        df["absent_cands"] = df["absent_cands"].apply(
            lambda x: clean_phrases_str(x) if pd.notnull(x) else ""
        )

        # Add 'doc_id' using DataFrame index if not already present
        if "doc_id" not in df.columns:
            df["doc_id"] = df.index.astype(str)
        else:  # Ensure doc_id is string
            df["doc_id"] = df["doc_id"].astype(str)

        return df

    def _validate_cache_columns(self) -> bool:
        """
        Validates that the cached DataFrame contains all required output columns for RankerDataset.

        Returns:
            bool: True if all required columns are present, False otherwise.
        """
        if self.processed_df is None:
            return False
        return self.required_output_columns.issubset(self.processed_df.columns)

    def _process_row(self, row_dict: Dict) -> Optional[Dict]:
        """
        Processes a single merged data row for the RankerModel.

        Args:
            row_dict (Dict): A dictionary representing a single merged data row.
                             Expected keys: 'abstract', 'absent' (gold phrases),
                             'absent_cands' (generated candidate phrases), 'doc_id'.

        Returns:
            Optional[Dict]: A dictionary containing processed features for the RankerModel:
                - 'src_input_ids': Token IDs for the (prefixed) abstract.
                - 'candidate_ids': List of token ID lists, one for each (prefixed) candidate.
                - 'cand_labels': List of binary labels (0/1) for candidates.
                - 'candidate_strings': List of original candidate strings.
                - 'doc_id': Document identifier.
                Returns None if processing fails (e.g., empty abstract).
        """
        abstract_text = row_dict.get("abstract", "")
        if not abstract_text.strip():
            self.logger.debug(
                f"Row {row_dict.get('doc_id', 'N/A')} has empty abstract. Skipping."
            )
            return None

        source_text_for_tokenizer = self.ranker_input_prefix + abstract_text
        tokenized_source = self.tokenizer(
            source_text_for_tokenizer,
            truncation=True,
            max_length=self.max_seq_length,
            add_special_tokens=True,
        )
        src_input_ids = tokenized_source["input_ids"]

        absent_gt_str = row_dict.get("absent", "")
        gt_absent_lemmas = {
            self._lemmatize_phrase(p) for p in _split_phrases(absent_gt_str)
        }

        absent_cands_field_str = row_dict.get("absent_cands", "")
        # These are original, cleaned strings, comma-separated
        original_candidate_strings = _split_phrases(absent_cands_field_str)

        if not original_candidate_strings:
            self.logger.debug(
                f"No individual candidates found for row {row_dict.get('doc_id', 'N/A')}. Skipping."
            )
            return None

        candidate_input_ids_list = []
        candidate_labels_list = []

        for cand_str in original_candidate_strings:
            cand_lemma = self._lemmatize_phrase(cand_str)  # Lemmatize for matching gold
            label = 1 if cand_lemma in gt_absent_lemmas else 0

            cand_text_for_tokenizer = (
                self.ranker_input_prefix + cand_str
            )  # Add prefix before tokenizing candidate
            tokenized_cand = self.tokenizer(
                cand_text_for_tokenizer,
                truncation=True,
                max_length=self.max_seq_length,
                add_special_tokens=True,  # Max length for candidate
            )
            candidate_input_ids_list.append(tokenized_cand["input_ids"])
            candidate_labels_list.append(label)

        if not candidate_input_ids_list:
            self.logger.debug(
                f"No valid tokenized candidates for row {row_dict.get('doc_id', 'N/A')}. Skipping."
            )
            return None

        return {
            "src_input_ids": src_input_ids,
            "candidate_ids": candidate_input_ids_list,  # List of token ID lists
            "cand_labels": candidate_labels_list,  # List of 0/1 labels
            "candidate_strings": original_candidate_strings,  # List of original strings for inference
            "doc_id": str(
                row_dict.get("doc_id", row_dict.get("_original_index", "N/A"))
            ),
        }

    def _validate_processed_data(self) -> None:
        """
        Validates integrity of the processed DataFrame for RankerDataset.

        Raises:
            ValueError: If required columns are missing or if candidate data lists
                        ('candidate_ids', 'cand_labels', 'candidate_strings')
                        have inconsistent lengths within a row.
        """
        self.logger.info(
            f"Validating processed data for RankerDataset (split: '{self.split}')..."
        )
        if self.processed_df is None or self.processed_df.empty:
            self.logger.warning(
                f"Processed DataFrame for RankerDataset ({self.split}) is empty. No validation."
            )
            return
        missing_cols = self.required_output_columns - set(self.processed_df.columns)
        if missing_cols:
            err_msg = f"Processed data for RankerDataset ({self.split}) is missing required columns: {missing_cols}"
            self.logger.error(err_msg)
            raise ValueError(err_msg)

        if (
            "candidate_ids" in self.processed_df.columns
            and "cand_labels" in self.processed_df.columns
            and "candidate_strings" in self.processed_df.columns
        ):
            mismatched_rows = self.processed_df.apply(
                lambda row: not (
                    len(row["candidate_ids"])
                    == len(row["cand_labels"])
                    == len(row["candidate_strings"])
                ),
                axis=1,
            )
            if mismatched_rows.any():
                num_mismatched = mismatched_rows.sum()
                self.logger.error(
                    f"Found {num_mismatched} rows with mismatch in lengths of 'candidate_ids', 'cand_labels', or 'candidate_strings'."
                )
                raise ValueError("Length mismatch in candidate data.")
        self.logger.info(
            f"Processed data validation for RankerDataset ({self.split}) successful."
        )

    def collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Collates a list of processed examples into a batch for the RankerModel.

        Args:
            batch (List[Dict]): A list of dictionaries, where each dictionary is a
                                processed example from `_process_row`.

        Returns:
            Dict[str, torch.Tensor]: A dictionary of batched tensors:
                - 'src_input_ids', 'src_attention_mask': For source documents.
                - 'candidate_ids', 'candidate_attention_mask': For candidate keyphrases.
                - 'cand_labels': Labels for candidates.
                - 'candidate_strings_batch': Original strings of candidates.
                - 'doc_ids': List of document IDs.
        """
        # Source document token IDs and attention masks
        src_ids_list = [ex["src_input_ids"] for ex in batch]
        max_src_len = max(len(s) for s in src_ids_list) if src_ids_list else 0
        if max_src_len == 0 and batch: max_src_len = 1  # Ensure dim exists if batch not empty

        batched_src_input_ids = torch.full(
            (len(batch), max_src_len), self.pad_token_id, dtype=torch.long
        )
        batched_src_attention_mask = torch.zeros(
            (len(batch), max_src_len), dtype=torch.long
        )

        for i, ids in enumerate(src_ids_list):
            current_len = len(ids)
            if current_len > 0:
                batched_src_input_ids[i, :current_len] = torch.tensor(ids, dtype=torch.long)
                batched_src_attention_mask[i, :current_len] = 1

        # Candidate token IDs, attention masks, and labels
        max_num_cands_in_batch = 0
        if batch:
            num_cands_per_sample = [len(ex.get("candidate_ids", [])) for ex in batch]
            if any(n > 0 for n in num_cands_per_sample):  # If any sample has candidates
                max_num_cands_in_batch = max(num_cands_per_sample)

        if max_num_cands_in_batch == 0:  # If no samples have candidates (e.g. all were filtered)
            max_num_cands_in_batch = 1  # Ensure tensor dim exists for consistency

        max_cand_token_len_in_batch = 0
        if batch:  # Iterate only if batch is not empty
            for ex in batch:
                if ex.get("candidate_ids"):
                    for cand_tokens in ex["candidate_ids"]:
                        if cand_tokens:  # Ensure candidate token list is not empty
                            max_cand_token_len_in_batch = max(
                                max_cand_token_len_in_batch, len(cand_tokens)
                            )
        if max_cand_token_len_in_batch == 0:  # If all candidates were empty lists or no candidates
            max_cand_token_len_in_batch = 1  # Ensure tensor dim exists

        batched_candidate_ids = torch.full(
            (len(batch), max_num_cands_in_batch, max_cand_token_len_in_batch),
            self.pad_token_id,
            dtype=torch.long,
        )
        batched_candidate_attention_mask = torch.zeros(
            (len(batch), max_num_cands_in_batch, max_cand_token_len_in_batch),
            dtype=torch.long,
        )
        batched_cand_labels = torch.full(
            (len(batch), max_num_cands_in_batch),
            -100,  # Use -100 for ignored labels (padding)
            dtype=torch.long,
        )

        batch_candidate_strings: List[List[str]] = []
        doc_ids_list = [ex.get("doc_id", str(i)) for i, ex in enumerate(batch)]

        for i, ex in enumerate(batch):
            current_candidate_ids_for_ex = ex.get("candidate_ids", [])
            current_cand_labels_for_ex = ex.get("cand_labels", [])
            # Ensure current_candidate_strings is a list (similar to GeneratorDataset fix)
            current_candidate_strings_for_ex = list(ex.get("candidate_strings", []))

            num_cands_this_example = len(current_candidate_ids_for_ex)

            # Pad candidate_strings for this example to max_num_cands_in_batch
            padded_strings_this_sample = (
                                                 current_candidate_strings_for_ex + [""] * max_num_cands_in_batch
                                         )[:max_num_cands_in_batch]
            batch_candidate_strings.append(padded_strings_this_sample)

            for j in range(num_cands_this_example):
                # This inner loop should only run if num_cands_this_example > 0.
                # j will be < max_num_cands_in_batch because num_cands_this_example <= max_num_cands_in_batch.

                cand_tokens = current_candidate_ids_for_ex[j]
                cand_len = len(cand_tokens)
                if 0 < cand_len <= max_cand_token_len_in_batch:  # Check if cand_len is valid
                    batched_candidate_ids[i, j, :cand_len] = torch.tensor(
                        cand_tokens, dtype=torch.long
                    )
                    batched_candidate_attention_mask[i, j, :cand_len] = 1

                if j < len(current_cand_labels_for_ex):  # Ensure label exists for this candidate
                    batched_cand_labels[i, j] = current_cand_labels_for_ex[j]
            # If num_cands_this_example is 0, the inner loop is skipped.
            # batched_candidate_ids[i,:,:] remains pad_token_id.
            # batched_candidate_attention_mask[i,:,:] remains 0.
            # batched_cand_labels[i,:] remains -100.
            # This is correct behavior for examples with no candidates.

        return {
            "src_input_ids": batched_src_input_ids,
            "src_attention_mask": batched_src_attention_mask,
            "candidate_ids": batched_candidate_ids,
            "candidate_attention_mask": batched_candidate_attention_mask,
            "cand_labels": batched_cand_labels,
            "candidate_strings_batch": batch_candidate_strings,
            "doc_ids": doc_ids_list,
        }
