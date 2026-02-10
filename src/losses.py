import torch
import torch.nn as nn


class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss (NT-Xent).

    This loss function is commonly used in contrastive learning frameworks such as SimCLR.
    It aims to pull positive pairs (e.g., an anchor and its augmentation, or a
    document and its true keyphrase) closer in the embedding space, while pushing
    negative pairs (e.g., an anchor and other samples in the batch) further apart.

    The loss is computed for each positive pair against all other samples in its
    "contrastive set" (which includes other positive pairs if not handled carefully,
    but typically the setup ensures one positive and N-1 negatives per anchor).

    Args:
        temperature (float): A scaling parameter for the logits (similarities).
            Lower temperatures lead to a sharper distribution of probabilities,
            emphasizing hard negatives more.
        reduction (str, optional): Specifies the reduction to apply to the output:
            'none' | 'mean' | 'sum'. 'mean' will average the loss over samples.
            Defaults to "mean".

    Attributes:
        temperature (float): The nt_xent_temperature scaling parameter.
        criterion (nn.CrossEntropyLoss): The underlying cross-entropy loss function.
    """

    def __init__(self, temperature: float, reduction: str = "mean"):
        """Initializes NTXentLoss with the given nt_xent_temperature and reduction method."""
        super(NTXentLoss, self).__init__()
        if temperature <= 0:
            raise ValueError("Temperature must be positive.")
        self.temperature = temperature
        # CrossEntropyLoss expects logits as (N, C) and targets as (N,) where C is num_classes.
        # In NT-Xent, for each anchor, the positive pair is one "class" and negatives are others.
        self.criterion = nn.CrossEntropyLoss(reduction=reduction)

    def forward(self, similarity_matrix: torch.Tensor) -> torch.Tensor:
        """
        Computes the NT-Xent loss.

        The input `similarity_matrix` is expected to be structured such that for each
        row `i` (representing an anchor sample), `similarity_matrix[i, i]` is the
        similarity with its positive pair, and `similarity_matrix[i, j]` (where `j != i`)
        are similarities with negative pairs. This structure is typical if the matrix
        is formed from `z_i` and `z_j` where `i` and `j` are indices of two views of
        the same batch, and positive pairs are at `(k,k)`.

        More generally, if `similarity_matrix` has shape `(N, M)` where `N` is the
        number of anchors and `M` is the size of the contrastive set for each anchor,
        and the first column `similarity_matrix[:, 0]` contains the positive pair
        similarities, then this loss function will work as intended.

        Args:
            similarity_matrix (torch.Tensor): A 2D tensor of similarity scores (logits).
                Shape `(batch_size, num_contrast_samples_per_anchor)`.
                It's assumed that for each row (anchor), the first element
                `similarity_matrix[i, 0]` is the similarity with the positive pair,
                and `similarity_matrix[i, 1:]` are similarities with negative pairs.

        Returns:
            torch.Tensor: The computed NT-Xent loss. If reduction is 'mean' or 'sum',
                          it's a scalar tensor. If 'none', it's shape (batch_size,).
        """
        if similarity_matrix.ndim != 2:
            raise ValueError(
                f"similarity_matrix must be a 2D tensor, but got shape {similarity_matrix.shape}"
            )
        if similarity_matrix.size(1) < 2:
            # Need at least one positive and one negative for contrastive loss.
            # If only one column, it's just the positive similarity, no negatives to contrast against.
            # Return 0 loss or raise error depending on desired behavior. For now, assume this is an issue.
            # Or handle by returning tensor(0.0) if this is a valid edge case.
            return torch.tensor(
                0.0,
                device=similarity_matrix.device,
                requires_grad=similarity_matrix.requires_grad,
            )

        # Scale logits by nt_xent_temperature
        scaled_logits = similarity_matrix / self.temperature

        # Create labels: for each anchor (row), the positive pair is at index 0.
        # CrossEntropyLoss expects class indices as labels.
        labels = torch.zeros(
            scaled_logits.shape[0], dtype=torch.long, device=scaled_logits.device
        )

        loss = self.criterion(scaled_logits, labels)
        return loss
