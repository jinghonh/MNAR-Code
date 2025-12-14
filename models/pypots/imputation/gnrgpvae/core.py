"""
The core wrapper assembles the submodules of GP-VAE imputation model
and takes over the forward progress of the algorithm.

"""

# Created by Jun Wang <jwangfx@connect.ust.hk> and Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause


from ...nn.modules import ModelCore
from ...nn.modules.gnrgpvae import BackboneGNRGPVAE


class GNRGPVAE_Core(ModelCore):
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
            beta=1,
            M=1,
            K=1,
            kernel="cauchy",
            sigma=1.0,
            length_scale=7.0,
            kernel_scales=1,
            window_size=24,
            alpha=1.0,
            gamma=1.0,
            discriminator_hidden_sizes=(128, 64),
            discriminator_conv_kernel_size=7,
    ):
        super().__init__()

        self.backbone = BackboneGNRGPVAE(
            n_features=n_features,
            n_steps=n_steps,
            latent_dim=latent_dim,
            encoder_sizes=encoder_sizes,
            decoder_sizes=decoder_sizes,
            beta=beta,
            M=M,
            K=K,
            alpha=alpha,
            gamma=gamma,
            kernel=kernel,
            sigma=sigma,
            length_scale=length_scale,
            kernel_scales=kernel_scales,
            window_size=window_size,
            discriminator_hidden_sizes=discriminator_hidden_sizes,
            discriminator_conv_kernel_size=discriminator_conv_kernel_size,
        )

    def forward(
            self,
            inputs: dict,
            calc_criterion: bool = False,
            n_sampling_times: int = 1,
    ) -> dict:
        """forward processing of the model

        Parameters
        ----------
        inputs : dict,
            The dictionary of the model input.

        calc_criterion : bool,
            Whether to calculate the loss in the model's forward pass.

        Returns
        -------
        results: dict
            The dictionary of the model output.
        """
        X = inputs["X"]
        missing_mask = inputs["missing_mask"]

        results = {}

        if calc_criterion:
            X_ori = inputs.get("X_ori")
            assert (
                    X_ori is not None
            ), "Training/validation inputs must provide 'X_ori' for adversarial supervision."
            losses = self.backbone(X, X_ori, missing_mask)
            results["loss"] = losses
        else:
            imputed_data, reconstruction = self.backbone.impute(
                X, missing_mask, n_sampling_times=n_sampling_times
            )
            results["imputation"] = imputed_data
            results["reconstruction"] = reconstruction

        return results
