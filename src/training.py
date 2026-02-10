from typing import Dict, Any, Optional, Tuple, Union, List
import torch
from torch import nn
from transformers import Trainer, EvalPrediction, PreTrainedModel
from src.logger import FileLogger


class CustomTrainer(Trainer):
    """
    A custom HuggingFace Trainer that overrides specific methods for custom
    loss computation, prediction steps, and metric calculations.

    This trainer is designed to work with models that might have a more complex
    output structure than standard HuggingFace models, particularly in how
    loss, logits, and labels for metrics are provided.

    Key Overrides:
    - `compute_loss`: Retrieves the loss directly from the model's output dictionary.
    - `prediction_step`: Ensures that logits and labels for metric computation
      are taken from specific keys in the model's output, rather than relying
      on default HuggingFace conventions.
    - `get_eval_dataloader` / `get_train_dataloader`: Customizes DataLoader creation
      to use a `collate_fn` defined on the dataset object if available.
    - `compute_metrics`: Calculates custom metrics like F1@k and F1@M (best F1
      over thresholds), and potentially updates the model's configuration
      (e.g., a threshold `theta`) based on evaluation results.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logger = FileLogger.get_logger()

    def compute_loss(
        self,
        model: PreTrainedModel,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        return_outputs: bool = False,
        **kwargs,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """
        Computes the loss for a batch of inputs.

        It expects the model's forward pass to return a dictionary that includes
        a 'loss' key.

        Args:
            model (PreTrainedModel): The model to compute the loss for.
            inputs (Dict[str, Union[torch.Tensor, Any]]): The inputs to the model.
            return_outputs (bool): Whether to return the model's full outputs
                                   along with the loss.

        Returns:
            Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
            The computed loss. If `return_outputs` is True, returns a tuple
            (loss, model_outputs).
        """
        outputs = model(**inputs)
        loss = outputs.get("loss")

        if loss is None:
            self.logger.error("Model output did not contain 'loss' key.")
            # Ensure a tensor is returned, on the correct device, and requires grad if in training
            loss = torch.tensor(
                0.0,
                device=model.device,
                requires_grad=model.training if hasattr(model, "training") else False,
            )

        return (loss, outputs) if return_outputs else loss

    def prediction_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Performs a prediction step on the model and returns loss, logits, and labels.

        This method is overridden to ensure that the logits and labels used for
        metric computation are explicitly taken from the 'logits' and 'labels'
        keys in the model's output dictionary. This allows models to provide
        custom-structured outputs for evaluation.

        Args:
            model (nn.Module): The model to perform the prediction step on.
            inputs (Dict[str, Union[torch.Tensor, Any]]): The inputs to the model.
            prediction_loss_only (bool): If True, only the loss is computed and returned.
            ignore_keys (Optional[List[str]]): A list of keys to ignore from the inputs.

        Returns:
            Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
            A tuple containing (loss, logits, labels). Logits and labels are None if
            `prediction_loss_only` is True.
        """
        inputs = self._prepare_inputs(inputs)
        if ignore_keys is None:
            ignore_keys = []

        with torch.no_grad():
            outputs = model(**inputs)  # Model's forward pass

            loss = outputs.get("loss")
            if loss is not None:
                loss = loss.detach()

            # Get logits and labels for metrics directly from model output
            logits_for_metric = outputs.get("logits")  # Expected key for metric logits
            labels_for_metric = outputs.get("labels")  # Expected key for metric labels

            if logits_for_metric is not None:
                logits_for_metric = logits_for_metric.detach()
            if labels_for_metric is not None:
                labels_for_metric = labels_for_metric.detach()

        if prediction_loss_only:
            return loss, None, None

        return loss, logits_for_metric, labels_for_metric

    def get_eval_dataloader(self, eval_dataset=None) -> torch.utils.data.DataLoader:
        """
        Returns the evaluation DataLoader.

        Overrides the base method to use a `collate_fn` from the `eval_dataset`
        if it's defined, otherwise falls back to `self.data_collator`.

        Args:
            eval_dataset (Optional[torch.utils.data.Dataset]): The dataset to use for
                evaluation. If None, `self.eval_dataset` is used.

        Returns:
            torch.utils.data.DataLoader: The evaluation DataLoader.
        """
        if eval_dataset is None and self.eval_dataset is None:
            raise ValueError("Trainer: evaluation requires an eval_dataset.")
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset

        # Use dataset's own collate_fn if available, otherwise use Trainer's default
        data_collator = getattr(eval_dataset, "collate_fn", self.data_collator)

        return torch.utils.data.DataLoader(
            eval_dataset,  # type: ignore
            batch_size=self.args.eval_batch_size,
            collate_fn=data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            drop_last=self.args.dataloader_drop_last,  # Usually False for eval
        )

    def get_train_dataloader(self) -> torch.utils.data.DataLoader:
        """
        Returns the training DataLoader.

        Overrides the base method to use a `collate_fn` from the `train_dataset`
        if it's defined, otherwise falls back to `self.data_collator`.
        Ensures shuffling is enabled for training.

        Returns:
            torch.utils.data.DataLoader: The training DataLoader.
        """
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = getattr(train_dataset, "collate_fn", self.data_collator)

        return torch.utils.data.DataLoader(
            train_dataset,  # type: ignore
            batch_size=self.args.train_batch_size,
            collate_fn=data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            shuffle=True,  # Explicitly True for training
            drop_last=self.args.dataloader_drop_last,
        )

    def compute_metrics(self, eval_pred: EvalPrediction) -> Dict[str, float]:
        """
        Computes evaluation metrics from `EvalPrediction`.

        This method uses the static `_calculate_metrics_static` to perform the
        actual metric calculations. It also handles updating the model's
        configuration (e.g., `theta` threshold) if the metrics include an
        optimized value for it.

        Args:
            eval_pred (EvalPrediction): The output from the prediction loop,
                containing predictions (logits) and label_ids (labels for metrics).

        Returns:
            Dict[str, float]: A dictionary of computed metrics.
        """
        if eval_pred.predictions is None or eval_pred.label_ids is None:
            self.logger.warning(
                "compute_metrics received None for predictions or label_ids. Returning empty metrics."
            )
            return {}

        logits_for_metric = torch.from_numpy(eval_pred.predictions)
        labels_for_metric = torch.from_numpy(eval_pred.label_ids)

        # The eval_loss is computed by Trainer separately.
        # Pass 0.0 as loss to _calculate_metrics_static as it's not used there for these specific metrics.
        metrics = CustomTrainer._calculate_metrics_static(
            loss=0.0, logits=logits_for_metric, labels=labels_for_metric
        )

        # Update model's config theta if a new best theta is found
        if "theta" in metrics and hasattr(self.model.config, "theta"):
            if self.model.config.theta != metrics["theta"]:
                self.logger.info(
                    f"Eval: Updating model config theta from {self.model.config.theta:.4f} to {metrics['theta']:.4f}"
                )
                self.model.config.theta = metrics["theta"]

        return metrics  # type: ignore

    @staticmethod
    def _calculate_metrics_static(
        loss: float, logits: torch.Tensor, labels: torch.Tensor
    ) -> Dict[str, Any]:
        """
        Statically calculates F1@k, Precision@k, Recall@k, and F1@M (best F1 over thresholds).

        Args:
            loss (float): The evaluation loss (not used in this specific calculation but part of signature).
            logits (torch.Tensor): A 2D tensor of prediction scores/logits
                (batch_size, num_candidates).
            labels (torch.Tensor): A 2D tensor of true labels (0 or 1, with -100 for padding)
                (batch_size, num_candidates).

        Returns:
            Dict[str, Any]: A dictionary containing calculated metrics:
                'f1_at_k', 'precision@k', 'recall@k',
                'f1_at_m', 'theta' (optimized threshold for F1@M),
                'precision@m', 'recall@m'.
        """
        score_dict: Dict[str, Any] = {}
        default_metrics = {
            "f1_at_k": 0.0,
            "precision@k": 0.0,
            "recall@k": 0.0,
            "f1_at_m": 0.0,
            "theta": 0.5,
            "precision@m": 0.0,
            "recall@m": 0.0,
        }

        if (
            logits.numel() == 0
            or labels.numel() == 0
            or logits.shape[0] != labels.shape[0]
            or (
                logits.ndim > 1
                and labels.ndim > 1
                and (labels.shape[1] == 0 or logits.shape[1] == 0)
            )  # Check if num_candidates is 0
        ):
            FileLogger.get_logger().warning(
                "Metrics calculation: Logits or labels are empty or mismatched. Returning default metrics."
            )
            score_dict.update(default_metrics)
            return score_dict

        device = logits.device
        k_val = 5  # Top-k for F1@k
        # Ensure num_samples and num_candidates_per_sample are derived safely
        num_samples = logits.shape[0]
        num_candidates_per_sample = logits.shape[1] if logits.ndim > 1 else 0

        try:
            logits = torch.nan_to_num(
                logits,
                nan=torch.finfo(logits.dtype).min,
                posinf=torch.finfo(logits.dtype).max,
                neginf=torch.finfo(logits.dtype).min,
            )

            sorted_logits, sorted_indices = torch.sort(logits, dim=1, descending=True)
            valid_labels_mask = labels != -100

            sorted_labels_raw = torch.gather(labels.long(), dim=1, index=sorted_indices)
            sorted_valid_mask = torch.gather(
                valid_labels_mask, dim=1, index=sorted_indices
            )

            actual_k = min(k_val, num_candidates_per_sample)
            if actual_k == 0:
                score_dict.update(
                    {k: 0.0 for k in ["f1_at_k", "precision@k", "recall@k"]}
                )
            else:
                top_k_labels = sorted_labels_raw[:, :actual_k]
                top_k_mask = sorted_valid_mask[:, :actual_k]

                tp_at_k = ((top_k_labels == 1) & top_k_mask).sum(dim=1).float()
                num_preds_at_k_eff = top_k_mask.sum(dim=1).float()
                num_actual_positives_total = (
                    ((labels == 1) & valid_labels_mask).sum(dim=1).float()
                )

                precision_at_k = tp_at_k / (num_preds_at_k_eff + 1e-9)
                recall_at_k = tp_at_k / (num_actual_positives_total + 1e-9)
                f1_at_k_per_sample = (
                    2
                    * (precision_at_k * recall_at_k)
                    / (precision_at_k + recall_at_k + 1e-9)
                )

                score_dict["f1_at_k"] = f1_at_k_per_sample.nan_to_num(0.0).mean().item()
                score_dict["precision@k"] = precision_at_k.nan_to_num(0.0).mean().item()
                score_dict["recall@k"] = recall_at_k.nan_to_num(0.0).mean().item()

            # F1@M (Best F1 over thresholds)
            best_f1_per_sample = torch.zeros(num_samples, device=device)
            best_theta_per_sample = torch.full((num_samples,), 0.5, device=device)
            precisions_at_m_agg, recalls_at_m_agg = [], []

            for i in range(num_samples):
                sample_valid_mask_original_order = valid_labels_mask[i]
                sample_logits_original_order_valid = logits[i][
                    sample_valid_mask_original_order
                ]
                sample_labels_original_order_valid = labels[i][
                    sample_valid_mask_original_order
                ].long()

                if sample_logits_original_order_valid.numel() == 0:
                    best_f1_per_sample[i] = 0.0
                    precisions_at_m_agg.append(torch.tensor(0.0, device=device))
                    recalls_at_m_agg.append(torch.tensor(0.0, device=device))
                    continue

                unique_threshold_cands = torch.unique(
                    sample_logits_original_order_valid, sorted=True
                )
                if (
                    unique_threshold_cands.numel() == 0
                ):  # Should be caught by outer numel check but defensive
                    thresholds_to_eval = torch.tensor(
                        [0.5], device=device
                    )  # Default threshold if no unique scores
                else:
                    thresholds_to_eval = torch.cat(
                        [
                            unique_threshold_cands,
                            unique_threshold_cands.min().unsqueeze(0)
                            - 1e-5,  # Ensure all items can be selected by one threshold
                        ]
                    )

                f1s_this_sample = torch.zeros(len(thresholds_to_eval), device=device)
                ps_this_sample_ths = torch.zeros(len(thresholds_to_eval), device=device)
                rs_this_sample_ths = torch.zeros(len(thresholds_to_eval), device=device)

                actual_pos_this_sample_valid = (
                    (sample_labels_original_order_valid == 1).sum().float()
                )

                if (
                    actual_pos_this_sample_valid == 0
                ):  # No positive labels in this sample
                    best_f1_per_sample[i] = 0.0
                    best_theta_per_sample[i] = (
                        sample_logits_original_order_valid.max() + 1e-5
                        if sample_logits_original_order_valid.numel() > 0
                        else 0.5
                    )
                    precisions_at_m_agg.append(
                        torch.tensor(
                            1.0
                            if sample_logits_original_order_valid.numel() == 0
                            else 0.0,
                            device=device,
                        )
                    )  # P=1 if no preds made and no actual positives
                    recalls_at_m_agg.append(torch.tensor(0.0, device=device))
                    continue

                for j_th, th_val in enumerate(thresholds_to_eval):
                    preds_at_th = sample_logits_original_order_valid >= th_val
                    tp_m = (
                        (preds_at_th & (sample_labels_original_order_valid == 1))
                        .sum()
                        .float()
                    )
                    num_preds_m = preds_at_th.sum().float()

                    p_m = tp_m / (num_preds_m + 1e-9)
                    r_m = tp_m / (actual_pos_this_sample_valid + 1e-9)
                    f1_m = 2 * (p_m * r_m) / (p_m + r_m + 1e-9)

                    f1s_this_sample[j_th] = f1_m.nan_to_num(0.0)
                    ps_this_sample_ths[j_th] = p_m.nan_to_num(0.0)
                    rs_this_sample_ths[j_th] = r_m.nan_to_num(0.0)

                if f1s_this_sample.numel() > 0:
                    max_f1_val, max_f1_idx = torch.max(f1s_this_sample, dim=0)
                    best_f1_per_sample[i] = max_f1_val
                    best_theta_per_sample[i] = thresholds_to_eval[max_f1_idx]
                    precisions_at_m_agg.append(ps_this_sample_ths[max_f1_idx])
                    recalls_at_m_agg.append(rs_this_sample_ths[max_f1_idx])

            score_dict["f1_at_m"] = best_f1_per_sample.nan_to_num(0.0).mean().item()
            score_dict["theta"] = best_theta_per_sample.nan_to_num(0.5).mean().item()
            score_dict["precision@m"] = (
                torch.stack(precisions_at_m_agg).nan_to_num(0.0).mean().item()
                if precisions_at_m_agg
                else 0.0
            )
            score_dict["recall@m"] = (
                torch.stack(recalls_at_m_agg).nan_to_num(0.0).mean().item()
                if recalls_at_m_agg
                else 0.0
            )

        except Exception as e_metrics:
            FileLogger.get_logger().error(
                f"Error in _calculate_metrics_static: {e_metrics}", exc_info=True
            )
            score_dict.update(default_metrics)

        for k, v in default_metrics.items():
            score_dict.setdefault(k, v)  # Ensure all expected keys are present
        return score_dict
