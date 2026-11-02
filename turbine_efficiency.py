"""Physics-informed estimation of steam-turbine isentropic efficiency."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from CoolProp.CoolProp import PropsSI


@dataclass(frozen=True)
class TurbineCase:
    """Operating conditions and synthetic measurement settings."""

    inlet_pressure_pa: float = 100e5
    inlet_temperature_k: float = 500.0 + 273.15
    outlet_pressure_pa: float = 1e5
    mass_flow_rate_kg_s: float = 5.0
    true_efficiency: float = 0.85
    noise_std_kw: float = 40.0
    sample_count: int = 30
    random_seed: int = 42

    def __post_init__(self) -> None:
        if self.inlet_pressure_pa <= self.outlet_pressure_pa:
            raise ValueError("Inlet pressure must exceed outlet pressure.")
        if self.inlet_temperature_k <= 0:
            raise ValueError("Inlet temperature must be above absolute zero.")
        if self.mass_flow_rate_kg_s <= 0:
            raise ValueError("Mass flow rate must be positive.")
        if not 0 < self.true_efficiency < 1:
            raise ValueError("True efficiency must be between 0 and 1.")
        if self.noise_std_kw < 0:
            raise ValueError("Noise standard deviation cannot be negative.")
        if self.sample_count < 2:
            raise ValueError("At least two measurement samples are required.")


@dataclass(frozen=True)
class TurbineDataset:
    """Mass-flow and power measurements, with units documented in field names."""

    mass_flow_kg_s: np.ndarray
    measured_power_kw: np.ndarray


@dataclass(frozen=True)
class EstimationResult:
    """Thermodynamic states and fitted turbine efficiency."""

    inlet_enthalpy_kj_kg: float
    inlet_entropy_j_kg_k: float
    ideal_outlet_enthalpy_kj_kg: float
    ideal_enthalpy_drop_kj_kg: float
    estimated_efficiency: float
    final_loss_mw_squared: float


def calculate_ideal_enthalpy_drop(case: TurbineCase) -> tuple[float, float, float]:
    """Return inlet enthalpy, inlet entropy, and ideal enthalpy drop."""
    inlet_enthalpy_j_kg = PropsSI(
        "H", "P", case.inlet_pressure_pa, "T", case.inlet_temperature_k, "Water"
    )
    inlet_entropy_j_kg_k = PropsSI(
        "S", "P", case.inlet_pressure_pa, "T", case.inlet_temperature_k, "Water"
    )
    ideal_outlet_enthalpy_j_kg = PropsSI(
        "H", "P", case.outlet_pressure_pa, "S", inlet_entropy_j_kg_k, "Water"
    )
    enthalpy_drop_kj_kg = (
        inlet_enthalpy_j_kg - ideal_outlet_enthalpy_j_kg
    ) / 1000.0
    if enthalpy_drop_kj_kg <= 0:
        raise ValueError("Calculated ideal turbine enthalpy drop must be positive.")
    return (
        inlet_enthalpy_j_kg / 1000.0,
        inlet_entropy_j_kg_k,
        enthalpy_drop_kj_kg,
    )


def generate_synthetic_measurements(
    case: TurbineCase, ideal_enthalpy_drop_kj_kg: float
) -> TurbineDataset:
    """Generate repeatable power measurements with explicitly synthetic noise."""
    rng = np.random.default_rng(case.random_seed)
    mass_flow_kg_s = np.linspace(
        0.2 * case.mass_flow_rate_kg_s,
        2.0 * case.mass_flow_rate_kg_s,
        case.sample_count,
    )
    ideal_power_kw = mass_flow_kg_s * ideal_enthalpy_drop_kj_kg
    measured_power_kw = (
        ideal_power_kw * case.true_efficiency
        + rng.normal(0.0, case.noise_std_kw, size=case.sample_count)
    )
    return TurbineDataset(mass_flow_kg_s, measured_power_kw)


def estimate_efficiency(
    dataset: TurbineDataset, ideal_enthalpy_drop_kj_kg: float
) -> tuple[float, float]:
    """Fit a bounded efficiency parameter by minimizing power prediction error."""
    if ideal_enthalpy_drop_kj_kg <= 0:
        raise ValueError("Ideal enthalpy drop must be positive.")
    if dataset.mass_flow_kg_s.size != dataset.measured_power_kw.size:
        raise ValueError("Mass-flow and power arrays must have matching lengths.")
    if dataset.mass_flow_kg_s.size < 2:
        raise ValueError("At least two measurement samples are required.")

    flow_tensor = torch.tensor(dataset.mass_flow_kg_s, dtype=torch.float64)
    power_tensor = torch.tensor(dataset.measured_power_kw, dtype=torch.float64)
    raw_efficiency = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    optimizer = torch.optim.Adam([raw_efficiency], lr=0.15)

    for _ in range(500):
        efficiency = torch.sigmoid(raw_efficiency)
        predicted_power_kw = flow_tensor * ideal_enthalpy_drop_kj_kg * efficiency
        loss = torch.mean(((predicted_power_kw - power_tensor) / 1000.0) ** 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    fitted_efficiency_tensor = torch.sigmoid(raw_efficiency)
    predicted_power_kw = flow_tensor * ideal_enthalpy_drop_kj_kg * fitted_efficiency_tensor
    final_loss = torch.mean(((predicted_power_kw - power_tensor) / 1000.0) ** 2)
    return fitted_efficiency_tensor.item(), final_loss.item()


def plot_fit(
    dataset: TurbineDataset,
    ideal_enthalpy_drop_kj_kg: float,
    estimated_efficiency: float,
    output_path: Path,
) -> None:
    """Save a comparison of synthetic measurements and the fitted model."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    flow_line = np.linspace(
        dataset.mass_flow_kg_s.min(), dataset.mass_flow_kg_s.max(), 200
    )
    plt.figure(figsize=(8, 5))
    plt.scatter(
        dataset.mass_flow_kg_s,
        dataset.measured_power_kw,
        label="Synthetic measurements",
    )
    plt.plot(
        flow_line,
        flow_line * ideal_enthalpy_drop_kj_kg * estimated_efficiency,
        label=f"Fitted model (eta={estimated_efficiency:.3f})",
    )
    plt.plot(
        flow_line,
        flow_line * ideal_enthalpy_drop_kj_kg,
        "--",
        label="Isentropic reference (eta=1)",
    )
    plt.xlabel("Steam mass flow rate (kg/s)")
    plt.ylabel("Turbine power (kW)")
    plt.title("Physics-informed turbine efficiency estimation")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def run_estimation(case: TurbineCase) -> tuple[EstimationResult, TurbineDataset]:
    inlet_h, inlet_s, ideal_drop = calculate_ideal_enthalpy_drop(case)
    dataset = generate_synthetic_measurements(case, ideal_drop)
    efficiency, loss = estimate_efficiency(dataset, ideal_drop)
    ideal_outlet_h = inlet_h - ideal_drop
    result = EstimationResult(
        inlet_h,
        inlet_s,
        ideal_outlet_h,
        ideal_drop,
        efficiency,
        loss,
    )
    return result, dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate steam-turbine efficiency from synthetic measurements."
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/turbine_efficiency_fit.png"),
        help="Path for the saved fit plot (use --no-plot to skip).",
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="Do not generate a plot."
    )
    args = parser.parse_args()

    case = TurbineCase()
    result, dataset = run_estimation(case)
    actual_power_kw = (
        case.mass_flow_rate_kg_s
        * result.ideal_enthalpy_drop_kj_kg
        * result.estimated_efficiency
    )

    print("Steam turbine efficiency estimation (synthetic measurements)")
    print(f"Inlet enthalpy: {result.inlet_enthalpy_kj_kg:.2f} kJ/kg")
    print(
        "Ideal outlet enthalpy: "
        f"{result.ideal_outlet_enthalpy_kj_kg:.2f} kJ/kg"
    )
    print(f"Isentropic enthalpy drop: {result.ideal_enthalpy_drop_kj_kg:.2f} kJ/kg")
    print(f"True synthetic efficiency: {case.true_efficiency:.3f}")
    print(f"Estimated efficiency: {result.estimated_efficiency:.3f}")
    print(f"Estimated power at nominal flow: {actual_power_kw / 1000:.3f} MW")
    print(f"Final loss: {result.final_loss_mw_squared:.6f} MW^2")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not args.no_plot:
        plot_fit(
            dataset,
            result.ideal_enthalpy_drop_kj_kg,
            result.estimated_efficiency,
            args.plot,
        )
        print(f"Plot saved to: {args.plot}")


if __name__ == "__main__":
    main()
