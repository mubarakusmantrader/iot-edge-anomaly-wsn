import pathlib, sys, unittest
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from wsn_edge.lora import lora_airtime, EnergyModel
from wsn_edge.detector import EwmaDetector
from wsn_edge.simulate import make_signal, simulate


class Tests(unittest.TestCase):
    def test_airtime_sf7_is_tens_of_ms_and_grows_with_sf(self):
        a7, a9 = lora_airtime(21, sf=7), lora_airtime(21, sf=9)
        self.assertTrue(0.04 < a7 < 0.08)
        self.assertGreater(a9, 3 * a7)

    def test_uplink_energy_is_positive_and_dominates_sensing(self):
        m = EnergyModel()
        self.assertGreater(m.e_uplink, 10 * m.e_sense)

    def test_detector_flags_spike_not_noise(self):
        rng = np.random.default_rng(1)
        d = EwmaDetector()
        flags = [d.update(round(20 + rng.normal(0, 0.2), 2)) for _ in range(2000)]
        self.assertLess(sum(flags), 5)
        self.assertTrue(d.update(30.0))

    def test_detector_flags_stuck_sensor(self):
        rng = np.random.default_rng(2)
        d = EwmaDetector()
        for _ in range(500):
            d.update(round(20 + rng.normal(0, 0.2), 2))
        self.assertTrue(any(d.update(20.0) for _ in range(20)))

    def test_signal_is_reproducible(self):
        a, ea = make_signal(8640, np.random.default_rng(3))
        b, eb = make_signal(8640, np.random.default_rng(3))
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(ea, eb)

    def test_edge_sends_fewer_packets_than_baseline(self):
        r = simulate(n_nodes=2, days=1, seed=0)
        self.assertLess(r["edge"]["uplinks_per_node_day"], 0.5 * r["baseline"]["uplinks_per_node_day"])


if __name__ == "__main__":
    unittest.main()
