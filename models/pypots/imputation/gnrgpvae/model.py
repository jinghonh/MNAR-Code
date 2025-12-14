"""
The implementation of GP-VAE for the partially-observed time-series imputation task.

"""

# Created by Jun Wang <jwangfx@connect.ust.hk> and Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause


from copy import deepcopy
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader

from .core import GNRGPVAE_Core
from ..base import BaseNNImputer
from ...data.checking import key_in_data_set
from ...data.dataset.base import BaseDataset
from ...nn.functional import autocast
from ...nn.modules.loss import Criterion
from ...utils.logging import logger


class GNRGPVAE(BaseNNImputer):
    """The PyTorch implementation of the GPVAE model :cite:`fortuin2020gpvae`.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    latent_dim / latent_size : int,
        The feature dimension of the latent embedding

    encoder_sizes : tuple,
        The tuple of the network size in encoder

    decoder_sizes : tuple,
        The tuple of the network size in decoder

    beta : float,
        The weight of KL divergence in ELBO.

    M : int,
        The number of Monte Carlo samples for ELBO estimation during training.

    K : int,
        The number of importance weights for IWAE model training loss.

    kernel: str
        The type of kernel function chosen in the Gaussain Process Proir. ["cauchy", "diffusion", "rbf", "matern"]

    sigma : float,
        The scale parameter for a kernel function

    length_scale : float,
        The length scale parameter for a kernel function

    kernel_scales : int,
        The number of different length scales over latent space dimensions

    window_size : int,
        Window size for the inference CNN.

    batch_size : int
        The batch size for training and evaluating the model.

    epochs : int
        The number of epochs for training the model.

    patience : int
        The patience for the early-stopping mechanism. Given a positive integer, the training process will be
        stopped when the model does not perform better after that number of epochs.
        Leaving it default as None will disable the early-stopping.

    lr : float
        Learning rate shared by the generator and discriminator optimizers.

    num_workers : int
        The number of subprocesses to use for data loading.
        `0` means data loading will be in the main process, i.e. there won't be subprocesses.

    device : :class:`torch.device` or list
        The device for the model to run on. It can be a string, a :class:`torch.device` object, or a list of them.
        If not given, will try to use CUDA devices first (will use the default CUDA device if there are multiple),
        then CPUs, considering CUDA and CPU are so far the main devices for people to train ML models.
        If given a list of devices, e.g. ['cuda:0', 'cuda:1'], or [torch.device('cuda:0'), torch.device('cuda:1')] , the
        model will be parallely trained on the multiple devices (so far only support parallel training on CUDA devices).
        Other devices like Google TPU and Apple Silicon accelerator MPS may be added in the future.

    saving_path : str
        The path for automatically saving model checkpoints and tensorboard files (i.e. loss values recorded during
        training into a tensorboard file). Will not save if not given.

    model_saving_strategy : str
        The strategy to save model checkpoints. It has to be one of [None, "best", "better"].
        No model will be saved when it is set as None.
        The "best" strategy will only automatically save the best model after the training finished.
        The "better" strategy will automatically save the model during training whenever the model performs
        better than in previous epochs.

    """

    def __init__(
            self,
            n_steps: int,
            n_features: int,
            latent_dim: Optional[int] = None,
            latent_size: Optional[int] = None,
            encoder_sizes: tuple = (64, 64),
            decoder_sizes: Tuple[int, ...] = (256, 256),
            beta: float = 1,
            alpha: float = 1.0,
            gamma: float = 1.0,
            discriminator_hidden_sizes: Tuple[int, ...] = (128, 64),
            discriminator_conv_kernel_size: int = 7,
            M: int = 1,
            K: int = 1,
            kernel: str = "cauchy",
            sigma: float = 1.0,
            length_scale: float = 7.0,
            kernel_scales: int = 1,
            window_size: int = 24,
            lr: float = 1e-3,
            batch_size: int = 32,
            epochs: int = 100,
            patience: Optional[int] = None,
            num_workers: int = 0,
            device: Union[str, torch.device, list] = None,
            saving_path: str = None,
            model_saving_strategy: str = "best",
            verbose: bool = True,
    ):
        super().__init__(
            training_loss=Criterion,
            validation_metric=Criterion,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience,
            num_workers=num_workers,
            device=device,
            saving_path=saving_path,
            model_saving_strategy=model_saving_strategy,
            verbose=verbose,
        )
        available_kernel_type = ["cauchy", "diffusion", "rbf", "matern"]
        assert kernel in available_kernel_type, f"kernel should be one of {available_kernel_type}, but got {kernel}"

        if latent_dim is None:
            latent_dim = latent_size
        elif latent_size is not None and latent_size != latent_dim:
            raise ValueError("latent_dim and latent_size must match if both are provided.")
        if latent_dim is None:
            raise ValueError("Either latent_dim or latent_size must be provided.")

        self.n_steps = n_steps
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.kernel = kernel
        self.encoder_sizes = encoder_sizes
        self.decoder_sizes = decoder_sizes
        self.beta = beta
        self.M = M
        self.K = K
        self.alpha = alpha
        self.gamma = gamma
        self.sigma = sigma
        self.length_scale = length_scale
        self.kernel_scales = kernel_scales
        self.discriminator_hidden_sizes = discriminator_hidden_sizes
        self.discriminator_conv_kernel_size = discriminator_conv_kernel_size
        self.window_size = window_size
        self.lr = lr
        self.lr_scheduler_step_size = 10
        self.lr_scheduler_gamma = 0.7

        self._build_model()

    def _build_model(self) -> None:
        """Build the model and initialize the optimizers and learning rate schedulers."""
        self.model = GNRGPVAE_Core(
            n_steps=self.n_steps,
            n_features=self.n_features,
            latent_dim=self.latent_dim,
            encoder_sizes=self.encoder_sizes,
            decoder_sizes=self.decoder_sizes,
            beta=self.beta,
            M=self.M,
            K=self.K,
            alpha=self.alpha,
            kernel=self.kernel,
            sigma=self.sigma,
            length_scale=self.length_scale,
            kernel_scales=self.kernel_scales,
            window_size=self.window_size,
            discriminator_hidden_sizes=self.discriminator_hidden_sizes,
            discriminator_conv_kernel_size=self.discriminator_conv_kernel_size,
            gamma=self.gamma,
        )

        self._send_model_to_given_device()
        self._print_model_size()

        params_g = (
                list(self.model.backbone.data_encoder.parameters())
                + list(self.model.backbone.data_decoder.parameters())
                + list(self.model.backbone.mask_decoder.parameters())
        )
        self.optimizer_g = optim.Adam(params_g, lr=self.lr)
        self.optimizer_d = optim.Adam(self.model.backbone.discriminator.parameters(), lr=self.lr)

        self.lr_scheduler_g = StepLR(
            self.optimizer_g,
            step_size=self.lr_scheduler_step_size,
            gamma=self.lr_scheduler_gamma,
        )
        self.lr_scheduler_d = StepLR(
            self.optimizer_d,
            step_size=self.lr_scheduler_step_size,
            gamma=self.lr_scheduler_gamma,
        )

    def _assemble_input_for_training(self, data: list) -> dict:
        (
            indices,
            X,
            missing_mask,
            X_ori,
            _,
        ) = self._send_data_to_given_device(data)

        inputs = {
            "indices": indices,
            "X": X,
            "missing_mask": missing_mask,
            "X_ori": X_ori,
        }

        return inputs

    def _assemble_input_for_validating(self, data: list) -> dict:
        # fetch data
        (
            indices,
            X,
            missing_mask,
            X_ori,
            _,
        ) = self._send_data_to_given_device(data)

        # assemble input data
        inputs = {
            "indices": indices,
            "X": X,
            "missing_mask": missing_mask,
            "X_ori": X_ori,
        }

        return inputs

    def _assemble_input_for_testing(self, data: list) -> dict:
        (
            indices,
            X,
            missing_mask,
        ) = self._send_data_to_given_device(data)

        return {
            "indices": indices,
            "X": X,
            "missing_mask": missing_mask,
        }

    def fit(
            self,
            train_set: Union[dict, str],
            val_set: Optional[Union[dict, str]] = None,
            file_type: str = "hdf5",
    ) -> None:
        # Step 1: wrap the input data with classes Dataset and DataLoader
        train_dataset = BaseDataset(
            train_set,
            return_X_ori=True,  # This must be True to get X_ori for adversarial training
            return_X_pred=False,
            return_y=False,
            file_type=file_type,
        )
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        val_dataloader = None
        if val_set is not None:
            if not key_in_data_set("X_ori", val_set):
                raise ValueError("val_set must contain 'X_ori' for model validation.")
            val_dataset = BaseDataset(
                val_set,
                return_X_ori=True,
                return_X_pred=False,
                return_y=False,
                file_type=file_type,
            )
            val_dataloader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )

        # Step 2: train the model and freeze it
        self._train_model(train_dataloader, val_dataloader)
        self.model.load_state_dict(self.best_model_dict)

        # Step 3: save the model if necessary
        self._auto_save_model_if_necessary(confirm_saving=self.model_saving_strategy == "best")

    def _train_model(self, train_loader, val_loader=None):
        # each training starts from the very beginning, so reset the loss and model dict here
        self.best_model_dict = None
        if self.validation_metric.lower_better:
            self.best_loss = float("inf")
        else:
            self.best_loss = float("-inf")

        try:
            training_step = 0
            for epoch in range(1, self.epochs + 1):
                self.model.train()
                epoch_train_loss_g_collector = []
                epoch_train_loss_d_collector = []

                discriminator = self.model.backbone.discriminator

                for idx, data in enumerate(train_loader):
                    training_step += 1
                    inputs = self._assemble_input_for_training(data)

                    with autocast(enabled=self.amp_enabled):
                        results = self.model(inputs, calc_criterion=True)
                        losses = results["loss"]
                        loss_d = losses["loss_d"]
                        loss_g = losses["loss"]

                    for param in discriminator.parameters():
                        param.requires_grad = True

                    self.optimizer_d.zero_grad()
                    loss_d.backward(retain_graph=True)

                    for param in discriminator.parameters():
                        param.requires_grad = False

                    self.optimizer_g.zero_grad()
                    loss_g.backward()
                    self.optimizer_g.step()

                    for param in discriminator.parameters():
                        param.requires_grad = True

                    self.optimizer_d.step()

                    epoch_train_loss_g_collector.append(loss_g.detach().item())
                    epoch_train_loss_d_collector.append(loss_d.detach().item())

                    if self.summary_writer is not None:
                        self._save_log_into_tb_file(training_step, "training", losses.copy())

                mean_train_loss_g = np.mean(epoch_train_loss_g_collector)
                mean_train_loss_d = np.mean(epoch_train_loss_d_collector)

                if val_loader is not None:
                    self.model.eval()
                    val_loss_collector = []
                    with torch.no_grad():
                        for idx, data in enumerate(val_loader):
                            inputs = self._assemble_input_for_validating(data)
                            with autocast(enabled=self.amp_enabled):
                                results = self.model(inputs, calc_criterion=True)
                            val_loss = results["loss"]["loss"]
                            val_loss_collector.append(val_loss.item())

                    mean_val_loss = np.mean(val_loss_collector)

                    if self.summary_writer is not None:
                        val_loss_dict = {
                            "val_metric/" + self.validation_metric_name: mean_val_loss,
                        }
                        self._save_log_into_tb_file(epoch, "validating", val_loss_dict)

                    logger.info(
                        f"Epoch {epoch:03d} - "
                        f"G_loss: {mean_train_loss_g:.4f}, D_loss: {mean_train_loss_d:.4f}, "
                        f"val_loss: {mean_val_loss:.4f}"
                    )
                    mean_loss_for_early_stopping = mean_val_loss
                else:
                    logger.info(
                        f"Epoch {epoch:03d} - "
                        f"G_loss: {mean_train_loss_g:.4f}, D_loss: {mean_train_loss_d:.4f}"
                    )
                    mean_loss_for_early_stopping = mean_train_loss_g

                if np.isnan(mean_loss_for_early_stopping):
                    logger.warning(f"‼️ Got NaN loss in epoch#{epoch}. This may lead to unexpected errors.")

                if (self.validation_metric.lower_better and mean_loss_for_early_stopping < self.best_loss) or \
                        (not self.validation_metric.lower_better and mean_loss_for_early_stopping > self.best_loss):
                    self.best_epoch = epoch
                    self.best_loss = mean_loss_for_early_stopping
                    self.best_model_dict = deepcopy(self.model.state_dict())
                    self.patience = self.original_patience
                else:
                    self.patience -= 1

                self._auto_save_model_if_necessary(
                    confirm_saving=self.best_epoch == epoch and self.model_saving_strategy == "better",
                    saving_name=f"{self.__class__.__name__}_epoch{epoch}_val_loss{mean_loss_for_early_stopping:.4f}",
                )

                if hasattr(self, "lr_scheduler_g") and self.lr_scheduler_g is not None:
                    self.lr_scheduler_g.step()
                if hasattr(self, "lr_scheduler_d") and self.lr_scheduler_d is not None:
                    self.lr_scheduler_d.step()

                if self.patience == 0:
                    logger.info("Exceeded the training patience. Terminating the training procedure...")
                    break

        except KeyboardInterrupt:  # if keyboard interrupt, only warning
            logger.warning("‼️ Training got interrupted by the user. Exist now ...")
        except Exception as e:  # other kind of exception follows below processing
            logger.error(f"❌ Exception: {e}")
            if self.best_model_dict is None:  # if no best model, raise error
                raise RuntimeError(
                    "Training got interrupted. Model was not trained. Please investigate the error printed above."
                )
            else:
                RuntimeWarning(
                    "Training got interrupted. Please investigate the error printed above.\n"
                    "Model got trained and will load the best checkpoint so far for testing.\n"
                    "If you don't want it, please try fit() again."
                )

        if np.isnan(self.best_loss) or self.best_loss == float("inf"):
            raise ValueError("Something is wrong. best_loss is NaN/Inf after training.")

        logger.info(f"Finished training. The best model is from epoch#{self.best_epoch}.")

    @torch.no_grad()
    def predict(
            self,
            test_set: Union[dict, str],
            file_type: str = "hdf5",
            n_sampling_times: int = 1,
    ) -> dict:
        """Make predictions for the input data with the trained model.

        Parameters
        ----------
        test_set :
            The test dataset for model to process, should be a dictionary including keys as 'X',
            or a path string locating a data file supported by PyPOTS (e.g. h5 file).
            If it is a dict, X should be array-like with shape [n_samples, n_steps, n_features],
            which is the time-series data for processing.
            If it is a path string, the path should point to a data file, e.g. a h5 file, which contains
            key-value pairs like a dict, and it has to include 'X' key.

        file_type :
            The type of the given file if test_set is a path string.

        n_sampling_times:
            The number of sampling times for the model to produce predictions.

        Returns
        -------
        result_dict :
            The dictionary containing the imputation results as key 'imputation' and latent variables if necessary.

        """

        assert n_sampling_times > 0, "n_sampling_times should be greater than 0."
        result_dict = super().predict(test_set, file_type, n_sampling_times=n_sampling_times)
        return result_dict

    def impute(
            self,
            test_set: Union[dict, str],
            file_type: str = "hdf5",
            n_sampling_times: int = 1,
    ) -> np.ndarray:
        """Impute missing values in the given data with the trained model.

        Parameters
        ----------
        test_set :
            The test dataset for model to process, should be a dictionary including keys as 'X',
            or a path string locating a data file supported by PyPOTS (e.g. h5 file).
            If it is a dict, X should be array-like with shape [n_samples, n_steps, n_features],
            which is the time-series data for processing.
            If it is a path string, the path should point to a data file, e.g. a h5 file, which contains
            key-value pairs like a dict, and it has to include 'X' key.

        file_type :
            The type of the given file if test_set is a path string.

        n_sampling_times:
            The number of sampling times for the model to produce predictions.

        Returns
        -------
        results:
            The imputed data samples.

        """

        assert n_sampling_times > 0, "n_sampling_times should be greater than 0."
        results = super().impute(test_set, file_type, n_sampling_times=n_sampling_times)
        return results
