# Changelog

## Unreleased

- The emulators run on Apple-silicon GPUs (PyTorch MPS backend). The device is chosen in the order CUDA, MPS, CPU.
- New `device` argument of `Emulator` and `PY21CMEMU_DEVICE` environment variable to choose the device, e.g. `Emulator("acg", device="cpu")`.
- The 2D PS samplers default to the same automatic device choice instead of `"cuda"`.
- Fixed: `Emulator.predict` and `make_param_array` take parameters normalized to the training range again, now through an explicit argument: `predict(..., normalized=True)` and `make_param_array(..., input_normalized=True)`. Since v3.0.0 normalized inputs were read as 21cmFAST units and normalized a second time, without a warning. For mcg, normalized inputs refer to the training range of the summaries.
- `predict` warns when a parameter lies outside the training range, where the emulator extrapolates. Inputs are still not clipped. A NaN parameter gives the same warning.
- Docs: the tutorials pass normalized inputs with `normalized=True` and plot the absolute errors of the acg emulator. The two 21cmFAST tutorials take the training-set settings from `emu.properties.cosmo_params`, `user_params` and `flag_options`, which are informative only, and compare with 21cmFAST v3, the version that produced the training set.

## v3 (mcg)

- Full 11-parameter emulator for molecular cooling galaxies (Pop II + Pop III).
- Emulates 2D cylindrical power spectrum P(k⊥, k∥) via a score-based diffusion model.
- Emulates global brightness temperature, neutral fraction, spin temperature, optical depth, and UV luminosity functions.

## v2 (radio)

- 5-parameter radio background emulator.
- Emulates radio temperature Tr in addition to the standard global quantities and 1D power spectrum.

## v1 (acg)

- Original 9-parameter emulator for atomic cooling galaxies (Pop II only).
- Emulates 21-cm power spectrum, global brightness temperature, IGM spin temperature, neutral fraction, Thomson optical depth τe, and UV luminosity functions.
