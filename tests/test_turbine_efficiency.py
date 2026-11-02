import unittest

import numpy as np

from turbine_efficiency import (
    TurbineCase,
    TurbineDataset,
    calculate_ideal_enthalpy_drop,
    estimate_efficiency,
    generate_synthetic_measurements,
)


class TurbineEfficiencyTests(unittest.TestCase):
    def test_coolprop_calculates_positive_ideal_enthalpy_drop(self) -> None:
        inlet_h, inlet_s, ideal_drop = calculate_ideal_enthalpy_drop(TurbineCase())

        self.assertGreater(inlet_h, 0)
        self.assertGreater(inlet_s, 0)
        self.assertGreater(ideal_drop, 0)

    def test_estimator_recovers_synthetic_efficiency(self) -> None:
        case = TurbineCase()
        _, _, ideal_drop = calculate_ideal_enthalpy_drop(case)
        dataset = generate_synthetic_measurements(case, ideal_drop)

        estimate, loss = estimate_efficiency(dataset, ideal_drop)

        self.assertAlmostEqual(estimate, case.true_efficiency, delta=0.01)
        self.assertGreaterEqual(estimate, 0.0)
        self.assertLessEqual(estimate, 1.0)
        self.assertGreaterEqual(loss, 0.0)

    def test_synthetic_measurements_are_reproducible(self) -> None:
        case = TurbineCase()
        first = generate_synthetic_measurements(case, 900.0)
        second = generate_synthetic_measurements(case, 900.0)

        np.testing.assert_array_equal(first.mass_flow_kg_s, second.mass_flow_kg_s)
        np.testing.assert_array_equal(first.measured_power_kw, second.measured_power_kw)

    def test_rejects_nonmatching_measurement_arrays(self) -> None:
        dataset = TurbineDataset(
            mass_flow_kg_s=np.array([1.0, 2.0]),
            measured_power_kw=np.array([100.0]),
        )

        with self.assertRaisesRegex(ValueError, "matching lengths"):
            estimate_efficiency(dataset, 900.0)

    def test_rejects_invalid_pressure_order(self) -> None:
        with self.assertRaisesRegex(ValueError, "Inlet pressure"):
            TurbineCase(inlet_pressure_pa=1e5, outlet_pressure_pa=2e5)


if __name__ == "__main__":
    unittest.main()
