"""LoRa airtime and a simple node energy model.

All electrical numbers are typical datasheet-style values (SX1276 radio, low power MCU).
They are ASSUMPTIONS for a simulation, not measurements from real hardware.
"""
import math
from dataclasses import dataclass


def lora_airtime(payload_bytes, sf=7, bw=125_000, cr=1, preamble=8, crc=True, explicit_header=True):
    """Time on air in seconds (Semtech AN1200.13 formula). cr=1 means coding rate 4/5."""
    de = 1 if (sf >= 11 and bw == 125_000) else 0
    ih = 0 if explicit_header else 1
    t_sym = (2 ** sf) / bw
    t_preamble = (preamble + 4.25) * t_sym
    num = 8 * payload_bytes - 4 * sf + 28 + (16 if crc else 0) - 20 * ih
    n_payload = 8 + max(math.ceil(num / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return t_preamble + n_payload * t_sym


@dataclass(frozen=True)
class EnergyModel:
    voltage: float = 3.3            # V
    tx_current: float = 0.044       # A, +13 dBm
    rx_current: float = 0.011       # A
    rx_window_s: float = 0.10       # s of listening after each uplink (class A, two short windows)
    sense_current: float = 0.008    # A, MCU awake while reading the sensor
    sense_time_s: float = 0.020     # s per sample
    cpu_detect_s: float = 0.001     # s extra MCU time per sample for the on-node detector
    sleep_current: float = 5e-6     # A
    payload_bytes: int = 8          # application payload
    mac_overhead_bytes: int = 13    # LoRaWAN-style header and MIC
    sf: int = 7
    battery_mah: float = 2500.0
    battery_usable: float = 0.8

    @property
    def airtime(self):
        return lora_airtime(self.payload_bytes + self.mac_overhead_bytes, sf=self.sf)

    @property
    def e_uplink(self):
        """Joules for one uplink including the receive windows."""
        return self.voltage * (self.tx_current * self.airtime + self.rx_current * self.rx_window_s)

    @property
    def e_sense(self):
        return self.voltage * self.sense_current * self.sense_time_s

    @property
    def e_detect(self):
        return self.voltage * self.sense_current * self.cpu_detect_s

    @property
    def p_sleep(self):
        return self.voltage * self.sleep_current

    def battery_joules(self):
        return self.battery_mah / 1000 * 3600 * self.voltage * self.battery_usable

    def node_energy(self, n_samples, n_uplinks, duration_s, on_node_detector=False):
        e = n_samples * self.e_sense + n_uplinks * self.e_uplink + self.p_sleep * duration_s
        if on_node_detector:
            e += n_samples * self.e_detect
        return e
