"""Module that interacts with the emulator models."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .inputs import (
    ACGEmulatorInput,
    MCGEmulatorInput,
    ParamVecType,
    RadioEmulatorInput,
)
from .outputs import (
    ACGEmulatorErrors,
    ACGRawEmulatorOutput,
    EmulatorErrors,
    EmulatorOutput,
    MCGEmulatorErrors,
    MCGRawEmulatorOutput,
    RadioEmulatorErrors,
    RadioRawEmulatorOutput,
)
from .properties import (
    DEFAULT_EMULATOR,
    EMULATOR_ACG,
    EMULATOR_MCG,
    EMULATOR_RADIO,
    emulator_properties,
    get_emulator_properties,
    resolve_emulator_name,
)
from .utils import get_device, get_gpu_count

log = logging.getLogger(__name__)


class Emulator:
    r"""A class that loads an emulator and uses it to obtain 21cmFAST summaries.

    Parameters
    ----------
    emulator : str, optional
        Which emulator to use. Default is 'mcg' (v3).

        Available emulators:

        +-----------+---------+-------------+--------+-----------------------------+
        | Name      | Aliases | Paper       | Params | Outputs                     |
        +===========+=========+=============+========+=============================+
        | ``mcg``   | v3, mh  | Breitman+26 | 11     | Tb, xHI, Ts, tau, 2D-PS,    |
        |           |         |             |        | UVLFs                       |
        +-----------+---------+-------------+--------+-----------------------------+
        | ``acg``   | v1      | Breitman+24 | 9      | Tb, xHI, Ts, tau, 1D-PS,    |
        |           |         |             |        | UVLFs                       |
        +-----------+---------+-------------+--------+-----------------------------+
        | ``radio`` | v2      | Cang+24     | 5      | Tb, xHI, Tr, tau, 1D-PS     |
        +-----------+---------+-------------+--------+-----------------------------+

        - **mcg** (Molecular Cooling Galaxies): Full 11-parameter emulator
          including mini-halos/molecular cooling galaxies. Predicts 2D power
          spectrum P(k_perp, k_par) using a score-based diffusion model.

        - **acg** (Atomic Cooling Galaxies): Original 9-parameter emulator
          for atomic cooling galaxies only. Predicts 1D spherically-averaged
          power spectrum P(k).

        - **radio**: Radio background emulator with 5 parameters. Predicts
          radio temperature Tr instead of spin temperature Ts.

    emulate_2d_ps : bool, optional
        Whether to emulate the 2D power spectrum (for 'mcg' only). Default is False
        since the 2D PS score model is slower than the LSTM. When False, the 1D PS
        from the LSTM model is used.
    device : str or torch.device, optional
        Torch device to run on, e.g. ``"cpu"``, ``"cuda"``, ``"cuda:1"`` or ``"mps"``.
        By default the ``PY21CMEMU_DEVICE`` environment variable if set, otherwise
        the first available of CUDA, Apple-silicon GPU (MPS) and CPU. With
        ``"cuda"`` the 2D PS sampling is spread over all GPUs; ``"cuda:1"`` uses
        that GPU only.
    model_path : str, optional
        Custom path to model weights (for 'mcg' score model only).
    PS_log_std : float, optional
        Custom PS normalization std (for 'mcg' only; log10 space).
    PS_log_mean : float, optional
        Custom PS normalization mean (for 'mcg' only; log10 space).
    PS_log_mean : float, optional
        Custom PS normalization mean (for 'mcg' only; log10 space).
    """

    def __init__(
        self,
        emulator: str = DEFAULT_EMULATOR,
        emulate_2d_ps: bool = False,
        device: str | torch.device | None = None,
    ):
        self.which_emulator = resolve_emulator_name(emulator)
        self.emulate_2d_ps = emulate_2d_ps
        self.device = get_device(device)

        if self.which_emulator == EMULATOR_ACG:
            # Load bundled PyTorch model (no download needed)
            from .models.acg.v1_pytorch import load_converted_model

            here = Path(__file__).parent
            model_path = here / "models/acg/default_model.pt"
            model = load_converted_model(str(model_path), self.device)
            self.inputs = ACGEmulatorInput()

        elif self.which_emulator == EMULATOR_RADIO:
            from .models.radio.model import Radio_Emulator

            here = Path(__file__).parent
            model = Radio_Emulator()
            model.load_state_dict(
                torch.load(
                    here / "models/radio/Radio_Background_Emu_Weights",
                    map_location=self.device,
                ),
            )
            model.to(self.device)
            model.eval()
            self.inputs = RadioEmulatorInput()

        elif self.which_emulator == EMULATOR_MCG:  # pragma: no branch
            from .models.mcg.lstm_model import MH_Emulator
            from .models.mcg.score_model import UNet
            from .sample_pytorch import GetEMSampler, GetODESampler
            from .sde import VPSDE

            self.properties = get_emulator_properties(emulator=EMULATOR_MCG)
            here = Path(__file__).parent

            # Model config matching production_ema training
            lstm_model = MH_Emulator(
                {
                    "n_params": 11,
                    "N_z": 93,
                    "N_LF_z": 7,
                    "N_mag": 45,
                    "N_PS_Z": 32,
                    "N_PS_K": 32,
                }
            )
            lstm_model.load_state_dict(
                torch.load(
                    here / "models/mcg/lstm_model_weights.pt", map_location=self.device
                )
            )
            lstm_model.to(self.device)
            lstm_model.eval()
            self.lstm_model = lstm_model

            self.score_model = None
            self.sample = None
            if self.emulate_2d_ps:
                ps_model_path = here / "models/mcg/score_model_weights.pt"

                score_model = UNet(
                    dim=(32, 64),
                    init_dim=48,
                    channels=1,
                    dim_mults=(1, 2, 4, 8, 16),
                    cdn_len=12,
                )
                # Weights are stored in float16 to stay under GitHub's 100MB limit.
                score_model.load_state_dict(
                    torch.load(
                        ps_model_path, map_location=self.device, weights_only=True
                    )
                )
                score_model.to(self.device)
                score_model.eval()
                self.score_model = score_model

                self.ps_log_mean = self.properties.PS_log_mean
                self.ps_log_std = self.properties.PS_log_std
                # Backward compatibility aliases
                self.ps_bias = self.ps_log_mean
                self.ps_scale = self.ps_log_std
                self._vpsde_cls = VPSDE
                self._em_sampler_cls = GetEMSampler
                self._ode_sampler_cls = GetODESampler

            self.inputs = MCGEmulatorInput()
            model = self.lstm_model

        self.model = model
        if self.which_emulator != EMULATOR_MCG:
            self.properties = emulator_properties(emulator=self.which_emulator)

    def __getattr__(self, name: str) -> Any:
        """Allow access to emulator properties directly from the emulator object."""
        if name == "properties":
            raise AttributeError(name)
        return getattr(self.properties, name)

    def _warn_outside_training_range(
        self, checks: list[tuple[np.ndarray, str, str]]
    ) -> None:
        """Warn once if any normalized parameter lies outside [0, 1].

        Parameters
        ----------
        checks : list of (theta, kind, label)
            Normalized parameters, the training limits they refer to, and a label
            that starts the message for those limits.
        """
        clauses = []
        for theta, kind, label in checks:
            message = self.inputs.out_of_range_message(theta, kind=kind)
            if message:
                clauses.append(label + message)
        if clauses:
            warnings.warn(
                "; ".join(clauses) + ". The emulator extrapolates. If the inputs"
                " are normalized, pass normalized=True.",
                UserWarning,
                stacklevel=3,
            )

    def predict(
        self,
        astro_params: ParamVecType,
        verbose: bool = False,
        ps_2d_redshifts: np.ndarray | None = None,
        n_ps_batch: int | None = None,
        n_lstm_batch: int | None = None,
        n_realisations: int = 100,
        sde: Any | None = None,
        denoise: bool = True,
        ps_sampling_method: str = "ode",
        normalized: bool = False,
    ) -> tuple[
        np.ndarray | tuple[np.ndarray | None, np.ndarray],
        EmulatorOutput,
        EmulatorErrors,
    ]:
        r"""Call the emulator, evaluate it at the given parameters, restore dimensions.

        Parameters
        ----------
        astro_params : np.ndarray or dict
            The astro parameters in 21cmFAST AstroParams input units, or
            normalized to the training range if ``normalized=True``.
            Dicts (e.g. p21.AstroParams.defining_dict) are also accepted formats.
            Arrays of only dicts are accepted as well (for batch evaluation).
        verbose : bool, optional
            If True, prints the emulator prediction.
        ps_2d_redshifts : np.ndarray, optional
            Redshifts at which to evaluate the 2D PS (for 'mcg' emulator only).
        n_ps_batch : int, optional
            Batch size for PS sampling.
        n_lstm_batch : int, optional
            Batch size for LSTM inference (for 'mcg' emulator only). If None,
            all parameter sets are evaluated in a single forward pass. Use this
            to avoid OOM errors when evaluating many parameter sets at once.
        n_realisations : int, optional
            Number of diffusion model realisations per redshift (default: 100).
            More realisations give better uncertainty estimates but take longer.
        sde : VPSDE, optional
            SDE object for diffusion sampling.
        denoise : bool, optional
            Whether to apply final denoising step.
        ps_sampling_method : str, optional
            Sampling method for 2D PS: 'em' (Euler-Maruyama, default) or 'ode'
            (probability flow ODE). 'em' is stochastic and recommended for
            uncertainty quantification. 'ode' is deterministic.
        normalized : bool, optional
            Whether ``astro_params`` are normalized to the training range (each
            range mapped linearly onto [0, 1]; for mcg, the training range of the
            summaries) instead of in 21cmFAST units. Default False. A warning lists
            any parameter outside the training range, where the emulator
            extrapolates.

        Returns
        -------
        theta : np.ndarray
            The normalized parameters used to evaluate the emulator.
        emu : EmulatorOutput
            The emulator output, with dimensions restored.
        errors : dict
            The mean error on the test set (i.e. independent of theta).
        """
        if self.which_emulator == EMULATOR_ACG:
            theta = self.inputs.make_param_array(
                astro_params, normed=True, input_normalized=normalized
            )
            self._warn_outside_training_range([(theta, "PS", "")])
            # PyTorch inference
            theta_t = torch.tensor(theta, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                raw = self.model.forward_stacked(theta_t).detach().cpu().numpy()
            emu = ACGRawEmulatorOutput(raw)
            emu = emu.get_renormalized()
            errors = self.get_errors(emu, theta)
            return theta, emu, errors

        if self.which_emulator == EMULATOR_RADIO:
            theta = self.inputs.make_param_array(
                astro_params, normed=True, input_normalized=normalized
            )
            self._warn_outside_training_range([(theta, "PS", "")])
            emu = RadioRawEmulatorOutput(
                self.model(torch.tensor(theta, dtype=torch.float32, device=self.device))
                .detach()
                .cpu()
                .numpy()
            )
            emu = emu.get_renormalized()
            errors = self.get_errors(emu, theta)
            return theta, emu, errors

        theta_PS = (
            self.inputs.make_param_array(
                astro_params, normed=True, kind="PS", input_normalized=normalized
            )
            if self.emulate_2d_ps
            else None
        )
        theta_LSTM = self.inputs.make_param_array(
            astro_params, normed=True, kind="LSTM", input_normalized=normalized
        )
        self._warn_outside_training_range(
            [(theta_LSTM, "summaries", "")]
            + ([(theta_PS, "PS", "2D PS model: ")] if theta_PS is not None else [])
        )

        # Pass raw params to model - model handles formatting internally
        theta_lstm_t = torch.tensor(theta_LSTM, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            if n_lstm_batch is None or n_lstm_batch >= theta_lstm_t.shape[0]:
                predicted = list(self.lstm_model(theta_lstm_t))
            else:
                chunks = torch.split(theta_lstm_t, n_lstm_batch, dim=0)
                batch_outputs = [self.lstm_model(chunk) for chunk in chunks]
                predicted = [
                    torch.cat([b[i] for b in batch_outputs], dim=0)
                    for i in range(len(batch_outputs[0]))
                ]

        if self.emulate_2d_ps:
            if ps_2d_redshifts is None:
                ps_2d_redshifts = self.properties.default_ps_redshifts
            n_zs = len(ps_2d_redshifts)
            n_params = theta_PS.shape[0]
            theta_sbm = self.inputs.format_theta(theta_PS, ps_2d_redshifts)
            if n_ps_batch is None:
                n_ps_batch = theta_sbm.shape[0]
            if sde is None:
                sde = self._vpsde_cls(beta_min=0.1, beta_max=20.0)

            # Select sampling method
            ps_sampling_method = ps_sampling_method.lower()
            if ps_sampling_method not in ("em", "ode"):
                raise ValueError(
                    f"ps_sampling_method must be 'em' or 'ode',"
                    f" got {ps_sampling_method!r}"
                )

            if ps_sampling_method == "em":
                self.sample = self._em_sampler_cls(
                    sde,
                    (n_ps_batch, n_realisations, 32, 64),
                    device=self.device,
                    denoise=denoise,
                ).get_em_sampler()
            else:  # ode
                self.sample = self._ode_sampler_cls(
                    sde,
                    (n_ps_batch, n_realisations, 32, 64),
                    device=self.device,
                    denoise=denoise,
                    rtol=1e-5,
                    atol=1e-5,
                ).get_ode_sampler()

            self._current_ps_method = ps_sampling_method
            self._n_realisations = n_realisations
            self._denoise = denoise

            theta_sbm = theta_sbm.reshape(
                (theta_sbm.shape[0] // n_ps_batch, n_ps_batch, theta_sbm.shape[1])
            )
            samples_pred = self.get_pred(theta_sbm, verbose=verbose)
            samples_pred = samples_pred.reshape(
                (theta_sbm.shape[0] * n_ps_batch, n_realisations, 32, 64)
            ).reshape((n_params, n_zs, n_realisations, 32, 64))
            predicted.extend([samples_pred, ps_2d_redshifts])
        else:
            self._current_ps_method = None
            predicted.extend([None, None])

        emu = MCGRawEmulatorOutput(predicted)
        emu = emu.get_renormalized()
        errors = self.get_errors(emu, theta_LSTM, theta_PS, ps_sampling_method)
        return (theta_PS, theta_LSTM), emu, errors

    @torch.no_grad()
    def get_pred_single(self, cdn: torch.Tensor) -> np.ndarray:
        """Run one diffusion-model forward pass on a single conditioning batch."""
        from .utils import reverse_transform

        cdn = cdn.to(self.device)
        samples = self.sample(self.score_model, cdn=cdn).cpu().detach()
        samples_w_units = reverse_transform(samples, self.ps_log_std, self.ps_log_mean)
        return samples_w_units.cpu().detach().numpy()

    @torch.no_grad()
    def get_pred(self, cdns: np.ndarray, verbose: bool = False) -> np.ndarray:
        """Run diffusion-model sampling, using multiple GPUs when available."""

        # Spread over all GPUs only for device "cuda"; "cuda:N" uses GPU N alone.
        on_all_gpus = self.device.type == "cuda" and self.device.index is None
        n_gpus = get_gpu_count() if on_all_gpus else 1

        # Single-GPU (or CPU) path – original sequential behaviour.
        if n_gpus <= 1:
            all_preds = []
            iterator = range(cdns.shape[0])
            if verbose:
                from tqdm import tqdm

                iterator = tqdm(iterator, desc="Computing 2D PS", unit="batch")
            for i in iterator:
                samples = self.get_pred_single(
                    torch.tensor(cdns[i], dtype=torch.float32)
                )
                all_preds.append(samples)
            return np.array(all_preds)

        return self._get_pred_multi_gpu(cdns)  # pragma: no cover

    def _get_pred_multi_gpu(self, cdns: np.ndarray) -> np.ndarray:  # pragma: no cover
        """Run diffusion-model sampling across multiple GPUs (internal helper)."""
        from concurrent.futures import ThreadPoolExecutor

        from .utils import reverse_transform

        n_gpus = get_gpu_count()
        n_ps_batch = cdns.shape[1]
        n_realisations = getattr(self, "_n_realisations", 100)
        denoise = getattr(self, "_denoise", True)
        config_key = (self._current_ps_method, n_ps_batch, n_realisations, denoise)

        if getattr(self, "_ps_gpu_config_key", None) != config_key:
            sde = self._vpsde_cls(beta_min=0.1, beta_max=20.0)
            # The loaded model sits on the current CUDA device, which need not be
            # cuda:0; reuse it there and load a replica on every other GPU.
            main_device = next(self.score_model.parameters()).device
            replicas = []
            for gpu_id in range(n_gpus):
                device = torch.device(f"cuda:{gpu_id}")
                if device == main_device:
                    model = self.score_model
                else:
                    from .models.mcg.score_model import UNet

                    here = Path(__file__).parent
                    model = UNet(
                        dim=(32, 64),
                        init_dim=48,
                        channels=1,
                        dim_mults=(1, 2, 4, 8, 16),
                        cdn_len=12,
                    )
                    model.load_state_dict(
                        torch.load(
                            here / "models/mcg/score_model_weights.pt",
                            map_location=device,
                            weights_only=True,
                        )
                    )
                    model.to(device)
                    model.eval()

                if self._current_ps_method == "em":
                    sampler = self._em_sampler_cls(
                        sde,
                        (n_ps_batch, n_realisations, 32, 64),
                        device=device,
                        denoise=denoise,
                    ).get_em_sampler()
                else:
                    sampler = self._ode_sampler_cls(
                        sde,
                        (n_ps_batch, n_realisations, 32, 64),
                        device=device,
                        denoise=denoise,
                        rtol=1e-5,
                        atol=1e-5,
                    ).get_ode_sampler()

                replicas.append((device, model, sampler))

            self._ps_gpu_replicas = replicas
            self._ps_gpu_config_key = config_key

        replicas = self._ps_gpu_replicas
        n_batches = cdns.shape[0]
        results: list = [None] * n_batches

        def _worker(gpu_id: int) -> None:
            device, model, sampler = replicas[gpu_id]
            for idx in range(gpu_id, n_batches, n_gpus):
                cdn_t = torch.tensor(cdns[idx], dtype=torch.float32, device=device)
                samples = sampler(model, cdn=cdn_t).cpu().detach()
                results[idx] = reverse_transform(
                    samples, self.ps_log_std, self.ps_log_mean
                ).numpy()

        with ThreadPoolExecutor(max_workers=n_gpus) as executor:
            futures = [executor.submit(_worker, g) for g in range(n_gpus)]
            for f in futures:
                f.result()  # re-raises any exception from a worker

        return np.array(results)

    def get_errors(
        self,
        emu: EmulatorOutput,
        theta_lstm: np.ndarray | None = None,
        theta_ps: np.ndarray | None = None,
        ps_sampling_method: str | None = None,
    ) -> ACGEmulatorErrors | RadioEmulatorErrors | MCGEmulatorErrors:
        """Calculate the emulator error on its outputs.

        Parameters
        ----------
        emu : EmulatorOutput
            The emulator output to compute errors for.
        theta_lstm : np.ndarray, optional
            Normalized LSTM parameters (for MCG emulator).
        theta_ps : np.ndarray, optional
            Normalized PS parameters (for MCG emulator with 2D PS).
        ps_sampling_method : str, optional
            Sampling method for 2D PS: 'em' or 'ode'.

        Returns
        -------
        EmulatorErrors
            ACGEmulatorErrors, RadioEmulatorErrors, or MCGEmulatorErrors
            depending on the emulator type. All provide dict-like access.

        See Also
        --------
        ACGEmulatorErrors : Errors for ACG/Default (v1) emulator.
        RadioEmulatorErrors : Errors for Radio (v2) emulator.
        MCGEmulatorErrors : Errors for MH/MCG (v3) emulator.
        """
        if self.which_emulator == EMULATOR_ACG:
            return ACGEmulatorErrors.from_output(emu, self.properties)
        elif self.which_emulator == EMULATOR_RADIO:
            return RadioEmulatorErrors.from_output(emu, self.properties)

        # For MCG emulator, use output-dependent absolute errors
        return MCGEmulatorErrors.from_output(
            output=emu,
            properties=self.properties,
            ps_sampling_method=ps_sampling_method or "ode",
        )
