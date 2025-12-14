"""

"""

# Created by Jun Wang <jwangfx@connect.ust.hk> and Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause


import numpy as np
import torch
import torch.nn as nn

from .layers import (
    GNRGPVAEEncoder,
    rbf_kernel,
    diffusion_kernel,
    matern_kernel,
    cauchy_kernel,
    GNRGPVAEDecoder,
    GNRGPVAEMaskDecoder,
    GNRGPVAEDiscriminator,
)


class BackboneGNRGPVAE(nn.Module):
    """model GPVAE with Gaussian Process prior

    Parameters
    ----------
    input_dim : int,
        the feature dimension of the input

    time_length : int,
        the length of each time series

    latent_dim : int,
        the feature dimension of the latent embedding

    encoder_sizes : tuple,
        the tuple of the network size in encoder

    decoder_sizes : tuple,
        the tuple of the network size in decoder

    beta : float,
        the weight of the KL divergence

    M : int,
        the number of Monte Carlo samples for ELBO estimation

    K : int,
        the number of importance weights for IWAE model

    kernel : str,
        the Gaussian Process kernel ["cauchy", "diffusion", "rbf", "matern"]

    sigma : float,
        the scale parameter for a kernel function

    length_scale : float,
        the length scale parameter for a kernel function

    kernel_scales : int,
        the number of different length scales over latent space dimensions
    """

    def __init__(
            self,
            n_features,
            n_steps,
            latent_dim,
            encoder_sizes=(64, 64),
            decoder_sizes=(64, 64),
            discriminator_hidden_sizes=(128, 64),
            discriminator_conv_kernel_size=7,
            beta=1,
            alpha=1.0,
            gamma=1.0,
            M=1,
            K=1,
            kernel="cauchy",
            sigma=1.0,
            length_scale=7.0,
            kernel_scales=1,
            window_size=24,
    ):
        super().__init__()
        self.kernel = kernel
        self.sigma = sigma
        self.length_scale = length_scale
        self.kernel_scales = kernel_scales

        self.input_dim = n_features
        self.time_length = n_steps
        self.latent_dim = latent_dim
        self.beta = beta
        self.alpha = alpha
        self.gamma = gamma
        self.data_encoder = GNRGPVAEEncoder(
            n_features, latent_dim, encoder_sizes, window_size
        )
        self.data_decoder = GNRGPVAEDecoder(latent_dim, n_features, decoder_sizes)
        self.mask_decoder = GNRGPVAEMaskDecoder(latent_dim, n_features, decoder_sizes)
        self.discriminator = GNRGPVAEDiscriminator(
            n_features, discriminator_hidden_sizes, discriminator_conv_kernel_size
        )
        self.M = M
        self.K = K

        self.prior = None

    def encode(self, x):
        return self.data_encoder(x)

    def decode(self, z):
        if not torch.is_tensor(z):
            z = torch.tensor(z).float()
        num_dim = len(z.shape)
        assert num_dim > 2
        return self.data_decoder(torch.transpose(z, num_dim - 1, num_dim - 2))

    @staticmethod
    def kl_divergence(a, b):
        return torch.distributions.kl.kl_divergence(a, b)

    def _init_prior(self, device="cpu"):
        # Compute kernel matrices for each latent dimension
        kernel_matrices = []
        for i in range(self.kernel_scales):
            if self.kernel == "rbf":
                kernel_matrices.append(rbf_kernel(self.time_length, self.length_scale / 2 ** i))
            elif self.kernel == "diffusion":
                kernel_matrices.append(diffusion_kernel(self.time_length, self.length_scale / 2 ** i))
            elif self.kernel == "matern":
                kernel_matrices.append(matern_kernel(self.time_length, self.length_scale / 2 ** i))
            elif self.kernel == "cauchy":
                kernel_matrices.append(cauchy_kernel(self.time_length, self.sigma, self.length_scale / 2 ** i))

        # Combine kernel matrices for each latent dimension
        tiled_matrices = []
        total = 0
        for i in range(self.kernel_scales):
            if i == self.kernel_scales - 1:
                multiplier = self.latent_dim - total
            else:
                multiplier = int(np.ceil(self.latent_dim / self.kernel_scales))
                total += multiplier
            tiled_matrices.append(torch.unsqueeze(kernel_matrices[i], 0).repeat(multiplier, 1, 1))
        kernel_matrix_tiled = torch.cat(tiled_matrices)
        assert len(kernel_matrix_tiled) == self.latent_dim
        prior = torch.distributions.MultivariateNormal(
            loc=torch.zeros(self.latent_dim, self.time_length, device=device),
            covariance_matrix=kernel_matrix_tiled.to(device),
        )
        return prior

    def impute(self, X, missing_mask, n_sampling_times=1):
        n_samples, n_steps, n_features = X.shape
        X = X.repeat(n_sampling_times, 1, 1)
        missing_mask = missing_mask.repeat(n_sampling_times, 1, 1).type(torch.bool)
        decode_x_mean = self.decode(self.encode(X).mean).mean
        imputed_data = decode_x_mean * ~missing_mask + X * missing_mask

        imputed_data = imputed_data.reshape(n_sampling_times, n_samples, n_steps, n_features).permute(1, 0, 2, 3)
        decode_x_mean = decode_x_mean.reshape(n_sampling_times, n_samples, n_steps, n_features).permute(1, 0, 2, 3)

        return imputed_data, decode_x_mean

    def forward(self, X, X_ori, missing_mask):
        X_repeated = X.repeat(self.K * self.M, 1, 1)
        missing_mask_repeated = missing_mask.repeat(self.K * self.M, 1, 1).type(torch.bool)

        if self.prior is None:
            self.prior = self._init_prior(device=X.device)

        qz_x = self.encode(X_repeated)
        z = qz_x.rsample()
        px_z = self.decode(z)
        reconstruction = px_z.mean  # Use mean for imputation and discriminator input

        z_transposed = torch.transpose(z, -1, -2)
        mask_prediction = self.mask_decoder(z_transposed)

        # Adversarial training part
        d_fake_probs = self.discriminator(reconstruction.detach(), missing_mask_repeated, mask_prediction.detach())
        d_real_probs = self.discriminator(X_ori.repeat(self.K * self.M, 1, 1), missing_mask_repeated,
                                          mask_prediction.detach())

        # 1. Discriminator loss
        loss_d_real = torch.nn.functional.binary_cross_entropy(d_real_probs, torch.ones_like(d_real_probs),
                                                               reduction='none')
        loss_d_fake = torch.nn.functional.binary_cross_entropy(d_fake_probs, torch.zeros_like(d_fake_probs),
                                                               reduction='none')
        loss_d = ((loss_d_real + loss_d_fake) * (1 - missing_mask_repeated.float())).mean()

        # 2. Generator's adversarial loss
        d_fake_probs_for_g = self.discriminator(reconstruction, missing_mask_repeated, mask_prediction)
        loss_g_adv = torch.nn.functional.binary_cross_entropy(d_fake_probs_for_g, torch.ones_like(d_fake_probs_for_g),
                                                              reduction='none')
        loss_g_adv = (loss_g_adv * (1 - missing_mask_repeated.float())).mean()

        # VAE and Mask decoder part
        nll = -px_z.log_prob(X_repeated)
        nll = torch.where(torch.isfinite(nll), nll, torch.zeros_like(nll))
        nll = torch.where(missing_mask_repeated, nll, torch.zeros_like(nll))
        nll = nll.mean()

        mask_recon_loss = torch.nn.functional.binary_cross_entropy(mask_prediction, missing_mask_repeated.float(),
                                                                   reduction="none")
        mask_recon_loss = mask_recon_loss.mean()

        if self.K > 1:
            kl = qz_x.log_prob(z) - self.prior.log_prob(z)
            kl = torch.where(torch.isfinite(kl), kl, torch.zeros_like(kl))
            kl = kl.mean()
        else:
            kl = self.kl_divergence(qz_x, self.prior)
            kl = torch.where(torch.isfinite(kl), kl, torch.zeros_like(kl))
            kl = kl.mean()

        # Combine losses for the generator
        loss_g_total = nll + self.beta * kl + self.alpha * mask_recon_loss + self.gamma * loss_g_adv

        return {
            "loss": loss_g_total,
            "loss_d": loss_d,
            "nll": nll,
            "kl_loss": kl,
            "mask_loss": mask_recon_loss,
            "loss_g_adv": loss_g_adv,
        }
