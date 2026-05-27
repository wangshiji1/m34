"""
波浪能发电仿真系统 - 波浪场建模模块

实现多种波浪谱模型：
- JONSWAP谱：适用于有限风区海浪
- Pierson-Moskowitz谱：适用于充分发展海浪
- Bretschneider谱：适用于风浪混合海况

支持方向波谱、不规则波模拟。
"""

import numpy as np
from scipy import signal
from typing import Tuple
from .models import WaveParameters, WaveFieldResult


class WaveFieldModel:
    """
    波浪场建模类

    基于线性波理论和频谱分析，生成不规则波浪场。
    支持多方向分量波叠加，模拟真实海况。
    """

    GRAVITY = 9.81
    WATER_DENSITY = 1025.0

    def __init__(self, params: WaveParameters):
        self.params = params
        self._validate_params()

    def _validate_params(self):
        if self.params.significant_wave_height <= 0:
            raise ValueError("有效波高必须大于0")
        if self.params.peak_period <= 0:
            raise ValueError("谱峰周期必须大于0")
        if self.params.water_depth <= 0:
            raise ValueError("水深必须大于0")
        if self.params.simulation_duration <= 0:
            raise ValueError("仿真时长必须大于0")
        if self.params.time_step <= 0:
            raise ValueError("时间步长必须大于0")

    def generate_spectrum(self) -> Tuple[np.ndarray, np.ndarray]:
        spectrum_type = self.params.spectrum_type

        if spectrum_type.value == "JONSWAP":
            return self._jonswap_spectrum()
        elif spectrum_type.value == "Pierson_Moskowitz":
            return self._pierson_moskowitz_spectrum()
        elif spectrum_type.value == "Bretschneider":
            return self._bretschneider_spectrum()
        else:
            return self._jonswap_spectrum()

    def _jonswap_spectrum(self) -> Tuple[np.ndarray, np.ndarray]:
        Hs = self.params.significant_wave_height
        Tp = self.params.peak_period
        gamma = self.params.gamma

        fp = 1.0 / Tp
        omega_p = 2 * np.pi * fp

        sigma = 0.07
        gamma_factor = gamma ** np.exp(-0.5 * ((np.array([1.0]) - 1) / sigma) ** 2)

        num_freqs = int(self.params.simulation_duration / self.params.time_step)
        freq_min = 0.01
        freq_max = 5.0
        frequencies = np.linspace(freq_min, freq_max, num_freqs)
        omega = 2 * np.pi * frequencies

        alpha = 0.0081

        sigma_arr = np.where(omega <= omega_p, 0.07, 0.09)
        r = np.exp(-((omega - omega_p) ** 2) / (2 * sigma_arr ** 2 * omega_p ** 2))
        gamma_factor = gamma ** r

        spectrum = alpha * self.GRAVITY ** 2 * omega ** (-5) * \
                   np.exp(-1.25 * (omega_p / omega) ** 4) * gamma_factor

        spectrum = np.maximum(spectrum, 0)

        return frequencies, spectrum

    def _pierson_moskowitz_spectrum(self) -> Tuple[np.ndarray, np.ndarray]:
        Hs = self.params.significant_wave_height
        Tp = self.params.peak_period

        fp = 1.0 / Tp
        omega_p = 2 * np.pi * fp

        num_freqs = int(self.params.simulation_duration / self.params.time_step)
        freq_min = 0.01
        freq_max = 5.0
        frequencies = np.linspace(freq_min, freq_max, num_freqs)
        omega = 2 * np.pi * frequencies

        alpha = 4 * np.pi ** 4 * Hs ** 2 / (Tp ** 4 * self.GRAVITY ** 2)

        spectrum = alpha * self.GRAVITY ** 2 * omega ** (-5) * \
                   np.exp(-(4 / 5) * (omega_p / omega) ** 4)

        spectrum = np.maximum(spectrum, 0)

        return frequencies, spectrum

    def _bretschneider_spectrum(self) -> Tuple[np.ndarray, np.ndarray]:
        Hs = self.params.significant_wave_height
        Tp = self.params.peak_period

        fp = 1.0 / Tp
        omega_p = 2 * np.pi * fp

        num_freqs = int(self.params.simulation_duration / self.params.time_step)
        freq_min = 0.01
        freq_max = 5.0
        frequencies = np.linspace(freq_min, freq_max, num_freqs)
        omega = 2 * np.pi * frequencies

        A = 173 * Hs ** 2 / Tp ** 4
        B = 691 / Tp ** 4

        spectrum = A * omega ** (-5) * np.exp(-B * omega ** (-4))

        spectrum = np.maximum(spectrum, 0)

        return frequencies, spectrum

    def generate_directional_spectrum(self) -> np.ndarray:
        frequencies, spectrum = self.generate_spectrum()
        num_freqs = len(frequencies)

        main_direction = np.radians(self.params.wave_direction)
        spreading = np.radians(self.params.directional_spreading)

        num_directions = 181
        directions = np.linspace(-np.pi, np.pi, num_directions)

        directional_spreading = np.zeros((num_directions, num_freqs))
        for i, direction in enumerate(directions):
            cos_n = np.cos(direction - main_direction)
            if cos_n > 0:
                s = self.params.directional_spreading
                spreading_function = (2 ** (2 * s - 1) * np.math.factorial(s) ** 2) / \
                                     (np.pi * np.math.factorial(2 * s)) * cos_n ** (2 * s)
            else:
                spreading_function = 0
            directional_spreading[i, :] = spreading_function

        directional_spectrum = spectrum[np.newaxis, :] * directional_spreading

        return directional_spectrum

    def simulate_wave_elevation(self) -> np.ndarray:
        frequencies, spectrum = self.generate_spectrum()
        num_freqs = len(frequencies)

        total_time = self.params.simulation_duration
        time_step = self.params.time_step
        num_steps = int(total_time / time_step)
        time = np.arange(0, total_time, time_step)

        random_phases = np.random.uniform(0, 2 * np.pi, num_freqs)

        wave_elevation = np.zeros(num_steps)
        for i, (freq, spec) in enumerate(zip(frequencies, spectrum)):
            amplitude = np.sqrt(2 * spec * (frequencies[1] - frequencies[0]))
            omega = 2 * np.pi * freq
            wave_elevation += amplitude * np.sin(omega * time + random_phases[i])

        return wave_elevation

    def simulate_wave_kinematics(self, wave_elevation: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        time_step = self.params.time_step
        total_time = self.params.simulation_duration
        num_steps = len(wave_elevation)
        time = np.arange(0, total_time, time_step)

        frequencies, spectrum = self.generate_spectrum()
        num_freqs = len(frequencies)

        random_phases = np.random.uniform(0, 2 * np.pi, num_freqs)

        wave_velocity = np.zeros(num_steps)
        wave_acceleration = np.zeros(num_steps)

        for i, (freq, spec) in enumerate(zip(frequencies, spectrum)):
            amplitude = np.sqrt(2 * spec * (frequencies[1] - frequencies[0]))
            omega = 2 * np.pi * freq

            wave_velocity += amplitude * omega * np.cos(omega * time + random_phases[i])
            wave_acceleration -= amplitude * omega ** 2 * np.sin(omega * time + random_phases[i])

        return wave_velocity, wave_acceleration

    def calculate_wave_energy(self) -> float:
        Hs = self.params.significant_wave_height
        energy = 0.125 * self.WATER_DENSITY * self.GRAVITY * Hs ** 2
        return energy

    def run(self) -> WaveFieldResult:
        total_time = self.params.simulation_duration
        time_step = self.params.time_step
        time = np.arange(0, total_time, time_step)

        wave_elevation = self.simulate_wave_elevation()
        wave_velocity, wave_acceleration = self.simulate_wave_kinematics(wave_elevation)
        frequencies, spectrum = self.generate_spectrum()
        wave_energy = self.calculate_wave_energy()

        return WaveFieldResult(
            time=time,
            wave_elevation=wave_elevation,
            wave_velocity=wave_velocity,
            wave_acceleration=wave_acceleration,
            frequency_spectrum=spectrum,
            frequencies=frequencies,
            wave_energy=wave_energy
        )


def create_wave_field(params: WaveParameters) -> WaveFieldResult:
    model = WaveFieldModel(params)
    return model.run()
