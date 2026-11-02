# Physics-Informed Steam Turbine Efficiency Estimation

An engineering + machine-learning portfolio project that combines real steam
properties with a differentiable energy-balance model to estimate turbine
isentropic efficiency from noisy power measurements.

> **Scope:** This is a reproducible educational demonstration, not a turbine
> design or operational recommendation. The measurements are synthetic; no
> plant or experimental dataset is included.

## Engineering model

CoolProp evaluates the inlet state and the ideal isentropic outlet state:

1. Inlet: specified pressure and temperature give specific enthalpy `h1` and
   entropy `s1`.
2. Ideal outlet: outlet pressure and inlet entropy give `h2s`.
3. Ideal enthalpy drop: `dh_s = h1 - h2s`.
4. Turbine power model: `P = m_dot * dh_s * eta_is`.

The units are consistent because `kg/s * kJ/kg = kW`. PyTorch represents
`eta_is` as a trainable scalar passed through a sigmoid, constraining it to
`0 < eta_is < 1`. Adam minimizes mean squared power error, scaled to MW for
numerical conditioning. The synthetic measurement seed is fixed so the run
and tests are repeatable.

## Results

With the default operating case and fixed synthetic noise, the fitted
efficiency should be close to the hidden synthetic value of `0.85`. Running the
script prints the calculated thermodynamic states, fitted efficiency, power
estimate, loss, and whether CUDA is available. The chart compares noisy
measurements, the fitted model, and the ideal reference.

## Run locally

Python 3.10 or later is required. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python test.py
```

The same entry point can skip chart generation or save it elsewhere:

```powershell
python test.py --no-plot
python test.py --plot outputs\fit.png
```

Alternatively, install the project and run its command:

```powershell
python -m pip install .
turbine-efficiency
```

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests check the CoolProp state calculation, recovery of the synthetic
efficiency, deterministic data generation, and validation of input data.

## Assumptions and limitations

- Steady, adiabatic turbine; kinetic and potential energy changes are ignored.
- The ideal enthalpy drop is treated as known; only efficiency is estimated.
- Noise is independent, zero-mean Gaussian noise added to synthetic power.
- The model does not represent off-design losses, heat transfer, sensor bias,
  uncertainty in thermodynamic properties, or transient behavior.
- A production study should validate the model with documented, authorized
  measurements and quantify parameter uncertainty.

## Skills demonstrated

- Thermodynamic state evaluation and unit-consistent energy balances.
- Numerical optimization and automatic differentiation with PyTorch.
- Reproducible synthetic data, input validation, testing, and plotting.
- Clear separation between physical assumptions and learned parameters.
