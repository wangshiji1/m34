"""
波浪能发电仿真系统 - 功率输出预测模块

基于PTO（Power Take-Off）系统模型预测发电功率：
- 瞬时功率计算
- 平均功率和峰值功率
- 容量因子
- 年发电量估算
- 功率谱分析
"""

import numpy as np
from scipy import signal
from typing import Tuple
from .models import (
    WaveParameters,
    StructureParameters,
    PowerSystemParameters,
    StructureResponse,
    PowerOutputResult
)


class PowerOutputPredictor:
    """
    功率输出预测器

    基于线性和非线性PTO模型，计算波浪能转换装置的发电功率输出。
    考虑PTO效率、发电机效率和传动效率的影响。
    """

    def __init__(
        self,
        wave_params: WaveParameters,
        structure_params: StructureParameters,
        power_params: PowerSystemParameters
    ):
        self.wave_params = wave_params
        self.structure_params = structure_params
        self.power_params = power_params
        self._validate_params()

    def _validate_params(self):
        if self.power_params.pto_efficiency <= 0 or self.power_params.pto_efficiency > 1:
            raise ValueError("PTO效率必须在0到1之间")
        if self.power_params.generator_efficiency <= 0 or self.power_params.generator_efficiency > 1:
            raise ValueError("发电机效率必须在0到1之间")
        if self.power_params.transmission_efficiency <= 0 or self.power_params.transmission_efficiency > 1:
            raise ValueError("传动效率必须在0到1之间")
        if self.power_params.rated_power <= 0:
            raise ValueError("额定功率必须大于0")

    def calculate_instantaneous_power(
        self,
        structure_response: StructureResponse
    ) -> np.ndarray:
        pto_damping = self.structure_params.pto_damping
        velocity = structure_response.velocity

        pto_power = pto_damping * velocity ** 2

        pto_efficiency = self.power_params.pto_efficiency
        generator_efficiency = self.power_params.generator_efficiency
        transmission_efficiency = self.power_params.transmission_efficiency

        total_efficiency = pto_efficiency * generator_efficiency * transmission_efficiency

        electrical_power = pto_power * total_efficiency

        cut_in_speed = self.power_params.cut_in_speed
        cut_out_speed = self.power_params.cut_out_speed
        rated_power = self.power_params.rated_power

        for i in range(len(electrical_power)):
            abs_velocity = abs(velocity[i])
            if abs_velocity < cut_in_speed or abs_velocity > cut_out_speed:
                electrical_power[i] = 0
            elif electrical_power[i] > rated_power:
                electrical_power[i] = rated_power

        return electrical_power

    def calculate_average_power(self, instantaneous_power: np.ndarray) -> float:
        return np.mean(instantaneous_power)

    def calculate_peak_power(self, instantaneous_power: np.ndarray) -> float:
        return np.max(instantaneous_power)

    def calculate_capacity_factor(
        self,
        average_power: float
    ) -> float:
        rated_power = self.power_params.rated_power
        return average_power / rated_power if rated_power > 0 else 0

    def calculate_annual_energy_production(
        self,
        average_power: float,
        capacity_factor: float
    ) -> float:
        hours_per_year = 8760
        return average_power * hours_per_year / 1000

    def calculate_power_spectrum(
        self,
        instantaneous_power: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        time_step = self.wave_params.time_step
        sampling_freq = 1.0 / time_step

        nperseg = min(len(instantaneous_power), 256)
        frequencies, power_spectrum = signal.welch(
            instantaneous_power,
            fs=sampling_freq,
            nperseg=nperseg
        )

        return frequencies, power_spectrum

    def calculate_pto_force(
        self,
        structure_response: StructureResponse
    ) -> np.ndarray:
        pto_damping = self.structure_params.pto_damping
        velocity = structure_response.velocity
        return pto_damping * velocity

    def calculate_hydraulic_efficiency(
        self,
        structure_response: StructureResponse
    ) -> np.ndarray:
        velocity = structure_response.velocity
        cut_in = self.power_params.cut_in_speed
        cut_out = self.power_params.cut_out_speed

        efficiency = np.ones_like(velocity)
        for i in range(len(velocity)):
            abs_vel = abs(velocity[i])
            if abs_vel < cut_in:
                efficiency[i] = 0
            elif abs_vel > cut_out:
                efficiency[i] = 0
            elif abs_vel < cut_in * 2:
                efficiency[i] = (abs_vel - cut_in) / cut_in

        return efficiency

    def run(self, structure_response: StructureResponse) -> PowerOutputResult:
        instantaneous_power = self.calculate_instantaneous_power(structure_response)
        average_power = self.calculate_average_power(instantaneous_power)
        peak_power = self.calculate_peak_power(instantaneous_power)
        capacity_factor = self.calculate_capacity_factor(average_power)
        annual_energy = self.calculate_annual_energy_production(average_power, capacity_factor)
        frequencies, power_spectrum = self.calculate_power_spectrum(instantaneous_power)

        return PowerOutputResult(
            time=structure_response.time,
            instantaneous_power=instantaneous_power,
            average_power=average_power,
            peak_power=peak_power,
            capacity_factor=capacity_factor,
            annual_energy_production=annual_energy,
            power_spectrum=power_spectrum,
            frequencies=frequencies
        )


def predict_power_output(
    wave_params: WaveParameters,
    structure_params: StructureParameters,
    power_params: PowerSystemParameters,
    structure_response: StructureResponse
) -> PowerOutputResult:
    predictor = PowerOutputPredictor(wave_params, structure_params, power_params)
    return predictor.run(structure_response)
