import argparse
import gc
import os
import random
from typing import List, Tuple, Dict, Any, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast

from src.logger import FileLogger


def cleanup_memory() -> None:
    """Performs garbage collection and clears CUDA cache if available."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def set_seed(seed: int) -> None:
    """
    Sets the seed for random number generators in Python, NumPy, and PyTorch.

    Args:
        seed (int): The seed value to use.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Note: Forcing strict determinism with cudnn.deterministic = True
        # and cudnn.benchmark = False can impact performance. These are
        # omitted by default for a balance of reproducibility and speed.


def seed_worker(worker_id: int) -> None:
    """
    Seeds a DataLoader worker for reproducible data loading when num_workers > 0.

    Args:
        worker_id (int): The ID of the worker (unused in this simple seeding).
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def pad_tensors(
    tensor_list: List[torch.Tensor], padding_value: Union[int, float] = 0
) -> torch.Tensor:
    """
    Pads a list of 1D or 2D tensors to the maximum length/dimensions in the list
    and stacks them into a single tensor.

    This function is primarily designed for lists of tensors where dimensions
    might vary (e.g., scores per sample, labels per sample with varying numbers
    of candidates).

    Args:
        tensor_list (List[torch.Tensor]): A list of tensors to pad and stack.
            Tensors are expected to be 1D or 2D.
        padding_value (Union[int, float]): The value to use for padding.

    Returns:
        torch.Tensor: A single tensor containing all input tensors, padded and stacked.
                      Returns an empty tensor if the input list is empty.

    Raises:
        ValueError: If tensors in the list have incompatible numbers of dimensions
                    (e.g., mixing 1D and 2D after initial checks) or if stacking
                    fails after padding due to an unexpected shape mismatch.
    """
    if not tensor_list:
        return torch.empty(0)

    first_non_empty_tensor = next((t for t in tensor_list if t.numel() > 0), None)
    if first_non_empty_tensor is None:
        # All tensors are empty. Attempt to stack them; if they are compatible empty shapes,
        # like multiple (0, D) tensors, stack will produce (B, 0, D).
        try:
            # This handles cases like list of tensor([]) -> tensor of shape (B,0)
            # or list of tensor([[],[]]) which is (2,0) -> tensor of shape (B,2,0)
            return torch.stack(tensor_list, dim=0) if tensor_list else torch.empty(0)
        except RuntimeError:
            # If shapes are truly incompatible (e.g. list of tensor([]) and tensor([[],[]]))
            FileLogger.get_logger().warning(
                "pad_tensors: All tensors empty or incompatible for stacking, returning empty tensor."
            )
            return torch.empty(0)

    device = first_non_empty_tensor.device
    dtype = first_non_empty_tensor.dtype
    ndim = first_non_empty_tensor.ndim

    # Ensure all tensors are on the same device and have the same dtype
    processed_tensors = []
    for t in tensor_list:
        # Check for consistent ndim. If an empty tensor has fewer dims, it's problematic.
        # e.g. tensor([]) (1D) vs tensor([1,2]) (1D) is fine.
        # tensor([]) (1D) vs tensor([[1,2]]) (2D) is not, if ndim was set to 2 by first_non_empty_tensor.
        if (
            t.ndim != ndim and t.numel() > 0
        ):  # only check non-empty tensors for ndim consistency
            raise ValueError(
                f"Inconsistent tensor dimensions. Expected {ndim}D, got {t.ndim}D for tensor {t}"
            )
        processed_tensors.append(t.to(device=device, dtype=dtype))
    tensor_list = processed_tensors

    if ndim == 1:  # List of 1D tensors
        max_len = 0
        # Only calculate max_len if there's at least one non-empty tensor
        if any(t.numel() > 0 for t in tensor_list):
            max_len = max(t.size(0) for t in tensor_list if t.numel() > 0)
        # If all tensors are empty (e.g. [tensor([]), tensor([])]), max_len remains 0.

        padded_list = []
        for t in tensor_list:
            # Pad to max_len. If t is empty tensor([]), t.size(0) is 0.
            # If max_len is also 0, no padding needed.
            padding_needed = max_len - t.size(0)
            if padding_needed > 0:
                padded_t = F.pad(
                    t, (0, padding_needed), mode="constant", value=padding_value
                )
                padded_list.append(padded_t)
            else:
                padded_list.append(
                    t
                )  # Append as is if no padding needed or if shrinking (should not happen)
        return torch.stack(padded_list, dim=0)

    elif ndim == 2:  # List of 2D tensors
        max_dim0 = 0
        max_dim1 = 0

        non_empty_tensors = [t for t in tensor_list if t.numel() > 0]
        if (
            not non_empty_tensors
        ):  # All tensors are 2D but empty, e.g., list of (0,N) or (N,0) or (0,0)
            if tensor_list:  # If the original list was not empty
                example_shape = tensor_list[
                    0
                ].shape  # Take shape from the first empty tensor
                # Create a stack of tensors like (batch_size, example_shape[0], example_shape[1])
                return torch.full(
                    (len(tensor_list), *example_shape),
                    padding_value,
                    device=device,
                    dtype=dtype,
                )
            return torch.empty(
                0
            )  # Should not happen if tensor_list was not empty initially

        max_dim0 = max(t.size(0) for t in non_empty_tensors)
        max_dim1 = max(t.size(1) for t in non_empty_tensors)

        padded_list = []
        for t in tensor_list:
            pad_dim1 = max_dim1 - t.size(1)
            pad_dim0 = max_dim0 - t.size(0)
            current_padded_tensor = t
            if pad_dim1 > 0 or pad_dim0 > 0:
                padding_config = (
                    0,
                    pad_dim1 if pad_dim1 > 0 else 0,  # Pad right for dim1
                    0,
                    pad_dim0 if pad_dim0 > 0 else 0,  # Pad bottom for dim0
                )
                current_padded_tensor = F.pad(
                    t, padding_config, mode="constant", value=padding_value
                )
            padded_list.append(current_padded_tensor)
        try:
            return torch.stack(padded_list, dim=0)
        except RuntimeError as e:
            FileLogger.get_logger().error(
                f"Error stacking 2D padded tensors: {e}. Shapes: {[p.shape for p in padded_list]}",
                exc_info=True,
            )
            raise e  # Re-raise as this indicates a fundamental issue not caught by ndim check

    else:  # Handles 0D or >2D tensors
        try:
            return torch.stack(tensor_list, dim=0)
        except RuntimeError as e:
            shapes = [t.shape for t in tensor_list]
            FileLogger.get_logger().error(
                f"Failed to stack tensors of ndim {ndim}. Shapes: {shapes}. Error: {e}",
                exc_info=True,
            )
            raise ValueError(
                f"Cannot stack tensors with shapes {shapes}. Ensure all tensors in list have compatible shapes for stacking."
            ) from e


def compute_contrastive_scores(
    candidate_embs: torch.Tensor,
    doc_embs: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,  # Device is somewhat redundant if tensors are already on the correct device
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """
    Computes cosine similarity scores between document and candidate embeddings,
    and prepares logits for contrastive loss (NTXentLoss).

    Args:
        candidate_embs (torch.Tensor): Batch of candidate embeddings.
            Shape: (batch_size, num_candidates, embedding_dim).
        doc_embs (torch.Tensor): Batch of document embeddings.
            Shape: (batch_size, embedding_dim).
        labels (torch.Tensor): Batch of labels for candidates (0 for negative,
            1 for positive, -100 for padding/ignored).
            Shape: (batch_size, num_candidates).
        device (torch.device): The device to perform computations on.

    Returns:
        Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        - all_logits_list: List of 1D tensors, each containing cosine similarity
          scores for valid candidates of a sample.
        - all_labels_list: List of 1D tensors, each containing labels (0/1) for
          the corresponding valid candidates in `all_logits_list`.
        - contrastive_logits_list: List of 1D tensors, where each tensor is
          formatted for NTXentLoss: [positive_score, neg1_score, neg2_score, ...].
          One such tensor is created for each positive candidate in the batch.
    """
    if not (candidate_embs.size(0) == doc_embs.size(0) == labels.size(0)):
        raise ValueError(
            f"Batch size mismatch: cand_embs {candidate_embs.shape}, doc_embs {doc_embs.shape}, labels {labels.shape}."
        )
    # Check num_candidates dimension if candidate_embs and labels are not flat
    if (
        candidate_embs.ndim > 1
        and labels.ndim > 1
        and candidate_embs.size(1) != labels.size(1)
    ):
        raise ValueError(
            f"Num candidates mismatch: cand_embs {candidate_embs.shape[1]}, labels {labels.shape[1]}."
        )

    batch_size = labels.shape[0]
    all_logits_list: List[torch.Tensor] = []
    all_labels_list: List[torch.Tensor] = []
    contrastive_logits_list: List[torch.Tensor] = []

    doc_embs_norm = F.normalize(doc_embs, p=2, dim=-1)
    cand_embs_norm = F.normalize(candidate_embs, p=2, dim=-1)

    for i in range(batch_size):
        current_doc_emb_norm = doc_embs_norm[i].to(device)  # Ensure on correct device
        current_cand_embs_norm = cand_embs_norm[i].to(device)
        current_labels = labels[i].to(device)

        valid_mask = current_labels != -100
        if not valid_mask.any():
            all_logits_list.append(torch.empty(0, device=device))
            all_labels_list.append(torch.empty(0, dtype=torch.long, device=device))
            continue

        valid_cand_embs_norm = current_cand_embs_norm[valid_mask]
        valid_labels = current_labels[valid_mask].long()

        if valid_cand_embs_norm.numel() == 0:  # Should be caught by valid_mask.any()
            all_logits_list.append(torch.empty(0, device=device))
            all_labels_list.append(torch.empty(0, dtype=torch.long, device=device))
            continue

        # Compute cosine similarities
        similarities = (valid_cand_embs_norm * current_doc_emb_norm.unsqueeze(0)).sum(
            dim=-1
        )

        all_logits_list.append(similarities)
        all_labels_list.append(valid_labels)

        positive_scores = similarities[valid_labels == 1]
        negative_scores = similarities[valid_labels == 0]

        if positive_scores.numel() == 0:
            continue

        for pos_score in positive_scores:
            # Each contrastive set has one positive and all available negatives for that sample
            current_contrastive_set = torch.cat(
                [pos_score.unsqueeze(0), negative_scores]
            )
            if (
                current_contrastive_set.numel() >= 2
            ):  # Must have at least one positive and one negative
                contrastive_logits_list.append(current_contrastive_set)

    return all_logits_list, all_labels_list, contrastive_logits_list


def select_candidates_indices(
    scores: torch.Tensor,
    theta: float = 0.5,
    top_k: int = 5,
) -> torch.Tensor:
    """
    Selects candidate indices based on scores, a threshold, and top-k.

    The selection strategy is:
    1. Identify candidates with scores > `theta`.
    2. If the number of such candidates is >= `top_k`, select the `top_k`
       highest-scoring candidates from this group.
    3. If the number is < `top_k`, select all candidates above `theta`, and then
       supplement with the highest-scoring candidates from those with scores <= `theta`
       until `top_k` candidates are selected (or all candidates are exhausted).
    The final list of selected indices is sorted by their original scores in
    descending order.

    Args:
        scores (torch.Tensor): A 1D tensor of scores for candidates.
        theta (float): The score threshold.
        top_k (int): The maximum number of candidates to select.

    Returns:
        torch.Tensor: A 1D tensor of selected indices (long dtype) relative to
                      the input `scores` tensor, sorted by score descending.
                      Returns an empty tensor if no candidates are selected or if
                      `scores` is empty.
    """
    if scores.ndim != 1:
        raise ValueError(f"Scores must be a 1D tensor, but got {scores.ndim}D.")

    num_candidates = scores.size(0)
    if num_candidates == 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)

    # Ensure top_k is not greater than the number of available candidates
    actual_top_k = min(top_k, num_candidates)
    if actual_top_k == 0:  # If top_k is 0 (or becomes 0), select nothing
        return torch.empty(0, dtype=torch.long, device=scores.device)

    all_indices = torch.arange(num_candidates, device=scores.device)

    above_theta_mask = scores > theta
    indices_above_theta = all_indices[above_theta_mask]
    scores_above_theta = scores[above_theta_mask]

    selected_indices: torch.Tensor

    if indices_above_theta.numel() >= actual_top_k:
        # Enough candidates above theta, take top_k from them sorted by score
        _, sorted_relative_indices = torch.sort(scores_above_theta, descending=True)
        top_k_relative_indices = sorted_relative_indices[:actual_top_k]
        selected_indices = indices_above_theta[top_k_relative_indices]
    else:
        # Not enough above theta. Take all above theta (already sorted by score).
        _, sorted_relative_indices_above_theta = torch.sort(
            scores_above_theta, descending=True
        )
        initial_selection = indices_above_theta[sorted_relative_indices_above_theta]

        num_needed_to_reach_top_k = actual_top_k - initial_selection.numel()

        if num_needed_to_reach_top_k > 0:
            # Need to supplement from candidates <= theta
            below_or_equal_theta_mask = (
                scores <= theta
            )  # Could also use ~above_theta_mask
            # Ensure we don't re-select indices already in initial_selection if theta=0 and all scores are 0
            # This is implicitly handled as indices_above_theta and indices_below_theta are disjoint (for theta > min_score)
            # If theta can be such that a score is exactly theta, it's in below_or_equal.
            indices_below_theta = all_indices[below_or_equal_theta_mask]
            scores_below_theta = scores[below_or_equal_theta_mask]

            if indices_below_theta.numel() > 0:
                _, sorted_relative_indices_below = torch.sort(
                    scores_below_theta, descending=True
                )
                # Take up to num_needed_to_reach_top_k from these
                num_to_take_from_below = min(
                    num_needed_to_reach_top_k, indices_below_theta.numel()
                )
                supplemental_relative_indices = sorted_relative_indices_below[
                    :num_to_take_from_below
                ]
                supplemental_selection = indices_below_theta[
                    supplemental_relative_indices
                ]
                selected_indices = torch.cat(
                    [initial_selection, supplemental_selection]
                )
            else:  # No candidates below or equal to theta
                selected_indices = initial_selection
        else:  # initial_selection already contains actual_top_k or fewer (if total above theta < top_k)
            # This path means indices_above_theta.numel() was < actual_top_k, but num_needed became <=0.
            # This happens if initial_selection was exactly actual_top_k.
            selected_indices = initial_selection

    # Final sort of all selected_indices by their original scores to ensure descending order
    if selected_indices.numel() > 0:
        final_scores_of_selected = scores[selected_indices]
        _, final_sort_order = torch.sort(final_scores_of_selected, descending=True)
        selected_indices = selected_indices[final_sort_order]

    return selected_indices.long()


def select_candidates(
    scores: torch.Tensor,
    candidate_values: torch.Tensor,
    theta: float = 0.5,
    top_k: int = 5,
) -> torch.Tensor:
    """
    Selects candidate values based on their scores, a threshold, and top-k.

    This function first determines the indices of candidates to select using
    `select_candidates_indices`, then uses these indices to retrieve the
    corresponding values from `candidate_values`.

    Args:
        scores (torch.Tensor): A 1D tensor of scores for candidates.
        candidate_values (torch.Tensor): A tensor containing the actual candidate
            values (e.g., token IDs, original indices). The first dimension
            must match `scores.size(0)`.
        theta (float): The score threshold.
        top_k (int): The maximum number of candidates to select.

    Returns:
        torch.Tensor: A tensor containing the selected candidate values.
                      The first dimension will be the number of selected candidates.
                      Returns an appropriately shaped empty tensor if no candidates
                      are selected.
    """
    selected_indices = select_candidates_indices(scores, theta, top_k)

    if selected_indices.numel() > 0:
        return candidate_values[selected_indices]
    else:
        # Return empty tensor with same dtype and device as candidate_values,
        # and same trailing dimensions, but 0 in the first dimension.
        empty_shape = list(candidate_values.shape)
        empty_shape[0] = 0
        return torch.empty(
            tuple(empty_shape),
            dtype=candidate_values.dtype,
            device=candidate_values.device,
        )


def get_data_loader(
    args: argparse.Namespace, tokenizer: PreTrainedTokenizerFast, split: str
) -> DataLoader:
    """
    Creates and returns a DataLoader for a specified dataset split and stage.

    It uses lazy imports for `GeneratorDataset` and `RankerDataset` to avoid
    circular dependencies or loading dataset code unnecessarily.

    Args:
        args (argparse.Namespace): Parsed command-line arguments containing
            configurations for dataset paths, batch sizes, number of workers, etc.
        tokenizer (PreTrainedTokenizerFast): The HuggingFace tokenizer.
        split (str): The dataset split to load (e.g., "train", "valid", "test").

    Returns:
        DataLoader: The configured PyTorch DataLoader instance.

    Raises:
        RuntimeError: If DataLoader creation fails for any reason.
    """
    from src.datasets import GeneratorDataset, RankerDataset  # Lazy import

    logger = FileLogger.get_logger()
    logger.info(f"Initializing DataLoader for stage '{args.stage}', split '{split}'.")

    try:
        dataset_class = (
            GeneratorDataset if args.stage == "generation" else RankerDataset
        )
        dataset = dataset_class(args=args, tokenizer=tokenizer, split=split)

        # Determine batch size based on stage and split
        batch_size_attr = f"{split}_batch_size"
        batch_size: int
        # Inference stages (generation, ranking) might have specific batch sizes per split
        if args.stage in ["generation", "ranking"]:
            if hasattr(args, batch_size_attr):
                batch_size = getattr(args, batch_size_attr)
            else:
                # Fallback for inference if specific split batch size not provided in args
                default_bs = getattr(
                    args, "valid_batch_size", 8
                )  # Default to valid_batch_size or 8
                logger.warning(
                    f"Batch size '{batch_size_attr}' not found in args for {args.stage} stage. "
                    f"Using default: {default_bs} for split '{split}'."
                )
                batch_size = default_bs
        else:  # Fallback for other stages or if logic is extended (e.g. "training" stage if used directly here)
            # Note: For training, HuggingFace Trainer typically manages its own DataLoaders.
            # This function is more for standalone inference or data inspection.
            batch_size = getattr(
                args, "train_batch_size", 8
            )  # Default to train_batch_size or 8 for non-inference
            logger.warning(
                f"Stage '{args.stage}' is not typical for direct DataLoader creation via this util, or "
                f"'{batch_size_attr}' not found. Using batch_size: {batch_size} for split '{split}'."
            )

        num_workers = 0
        if hasattr(args, "num_workers") and args.num_workers > 0:
            cpu_cores = os.cpu_count()
            num_workers = min(
                args.num_workers, cpu_cores if cpu_cores is not None else 1
            )

        should_shuffle = split == "train"  # Shuffle only for training split

        loader_params: Dict[str, Any] = {
            "dataset": dataset,
            "batch_size": batch_size,
            "collate_fn": dataset.collate_fn,
            "shuffle": should_shuffle,
            "num_workers": num_workers,
            "pin_memory": torch.cuda.is_available(),  # True if CUDA available
            "persistent_workers": num_workers > 0
            and should_shuffle,  # Useful for training
            "drop_last": False,  # Typically False for evaluation/testing
        }

        if (
            should_shuffle and num_workers > 0
        ):  # For reproducible multi-worker shuffling
            loader_params["worker_init_fn"] = seed_worker
            g = torch.Generator()
            g.manual_seed(args.seed)  # Seed the DataLoader's sampler generator
            loader_params["generator"] = g

        return DataLoader(**loader_params)
    except Exception as e:
        logger.critical(
            f"Failed to create DataLoader for stage '{args.stage}', split '{split}': {str(e)}",
            exc_info=True,
        )
        raise RuntimeError(
            f"DataLoader creation failed for {args.stage}/{split}: {str(e)}"
        ) from e
