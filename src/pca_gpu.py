from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class GPUPCA:
    """PCA representation kept on CUDA.

    Components are learned from covariance sufficient statistics:
        C = E[x x^T] - mu mu^T
    """

    mean: torch.Tensor
    components: torch.Tensor
    explained_variance: torch.Tensor

    @property
    def n_components(self) -> int:
        return int(self.components.shape[0])

    @property
    def hidden_dim(self) -> int:
        return int(self.components.shape[1])

    def to(self, device: torch.device | str) -> "GPUPCA":
        device = torch.device(device)
        self.mean = self.mean.to(device=device, dtype=torch.float32)
        self.components = self.components.to(device=device, dtype=torch.float32)
        self.explained_variance = self.explained_variance.to(device=device, dtype=torch.float32)
        return self

    @torch.inference_mode()
    def transform(self, X: torch.Tensor) -> torch.Tensor:
        if X.ndim != 2:
            raise ValueError(f"Expected [N, D] tensor, got shape {tuple(X.shape)}")
        if X.shape[1] != self.hidden_dim:
            raise ValueError(f"Expected hidden dimension {self.hidden_dim}, got {X.shape[1]}")
        Xf = X.float()
        return (Xf - self.mean) @ self.components.T

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "mean": self.mean,
            "components": self.components,
            "explained_variance": self.explained_variance,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, torch.Tensor], device: torch.device | str) -> "GPUPCA":
        obj = cls(
            mean=state["mean"],
            components=state["components"],
            explained_variance=state["explained_variance"],
        )
        return obj.to(device)


class GPUPCACovarianceAccumulator:
    """Accumulate exact global PCA sufficient statistics on CUDA."""

    def __init__(self, hidden_dim: int, device: torch.device):
        if device.type != "cuda":
            raise RuntimeError("GPU PCA requires a CUDA device.")
        self.hidden_dim = int(hidden_dim)
        self.device = device
        self.count = 0
        self.sum_x = torch.zeros(self.hidden_dim, device=device, dtype=torch.float32)
        self.sum_xx = torch.zeros((self.hidden_dim, self.hidden_dim), device=device, dtype=torch.float32)

    @torch.inference_mode()
    def update(self, X: torch.Tensor) -> None:
        if X.numel() == 0:
            return
        if X.ndim != 2 or X.shape[1] != self.hidden_dim:
            raise ValueError(f"Expected [N, {self.hidden_dim}], got {tuple(X.shape)}")
        Xf = X.float()
        self.count += int(Xf.shape[0])
        self.sum_x.add_(Xf.sum(dim=0))
        self.sum_xx.add_(Xf.T @ Xf)

    @torch.inference_mode()
    def finalize(self, n_components: int) -> GPUPCA:
        if self.count == 0:
            raise ValueError("No vectors were accumulated for PCA.")
        if n_components <= 0 or n_components > self.hidden_dim:
            raise ValueError(
                f"n_components must be in [1, {self.hidden_dim}], got {n_components}."
            )
        mean = self.sum_x / float(self.count)
        covariance = self.sum_xx / float(self.count) - torch.outer(mean, mean)
        covariance = (covariance + covariance.T) * 0.5
        try:
            eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        except RuntimeError as gpu_exc:
            # CUDA's symmetric eigensolver can fail on ill-conditioned covariance
            # matrices even when the data pass itself completed. Retry the same
            # covariance PCA on CPU in float64; this changes only the numerical
            # backend/precision, not the PCA method or reference data.
            print(
                "[PCA] CUDA eigh failed; retrying covariance eigendecomposition "
                f"on CPU in float64 ({type(gpu_exc).__name__}: {gpu_exc})",
                flush=True,
            )
            mean_cpu = mean.detach().to(device="cpu", dtype=torch.float64)
            covariance_cpu = (
                self.sum_xx.detach().to(device="cpu", dtype=torch.float64)
                / float(self.count)
                - torch.outer(mean_cpu, mean_cpu)
            )
            covariance_cpu = (covariance_cpu + covariance_cpu.T) * 0.5
            if not torch.isfinite(covariance_cpu).all():
                raise RuntimeError(
                    "PCA covariance contains NaN or infinite values; "
                    "CPU float64 fallback cannot continue."
                ) from gpu_exc
            try:
                eigenvalues_cpu, eigenvectors_cpu = torch.linalg.eigh(covariance_cpu)
            except RuntimeError as cpu_exc:
                raise RuntimeError(
                    "PCA eigendecomposition failed on both CUDA and CPU float64."
                ) from cpu_exc
            eigenvalues = eigenvalues_cpu.to(device=self.device, dtype=torch.float32)
            eigenvectors = eigenvectors_cpu.to(device=self.device, dtype=torch.float32)

        top_values = eigenvalues[-n_components:].flip(0).clamp_min_(0.0)
        top_vectors = eigenvectors[:, -n_components:].flip(dims=[1]).T.contiguous()
        return GPUPCA(
            mean=mean.contiguous(),
            components=top_vectors,
            explained_variance=top_values.contiguous(),
        )


def save_pca(path: Path, pca: GPUPCA) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pca.state_dict(), path)


def load_pca(path: Path, device: torch.device) -> GPUPCA:
    if not path.exists():
        raise FileNotFoundError(path)
    state = torch.load(path, map_location=device, weights_only=True)
    return GPUPCA.from_state_dict(state, device)


def pca_paths(root: Path, model_name: str) -> list[Path]:
    return sorted((root / model_name).glob("layer_*.pt"))
