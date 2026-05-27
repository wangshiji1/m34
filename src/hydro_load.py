"""
波浪能发电仿真系统 - 水动力载荷计算模块

基于势流理论计算波浪作用于装置的水动力载荷：
- 激励力 (Excitation Force)
- 辐射力 (Radiation Force)
- 静水恢复力 (Hydrostatic Restoring Force)

支持频域到时域转换，考虑粘性阻尼和非线性效应。
"""

import numpy as np
from scipy import integrate
from typing import Tuple
from .models import (
    WaveParameters,
    StructureParameters,
    WaveFieldResult,
    HydroLoadResult
)


class HydroLoadCalculator:
    """
    水动力载荷计算器

    基于Morison方程和势流理论，计算波浪作用下的水动力载荷。
    支持线性和非线性水动力分析。
    """

    WATER_DENSITY = 1025.0
    GRAVITY = 9.81

    def __init__(self, wave_params: WaveParameters, structure_params: StructureParameters):
        self.wave_params = wave_params
        self.structure_params = structure_params
        self._validate_params()

    def _validate_params(self):
        if self.structure_params.buoy_radius <= 0:
            raise ValueError("浮体半径必须大于0")
        if self.structure_params.draft <= 0:
            raise ValueError("吃水深度必须大于0")
        if self.structure_params.mass <= 0:
            raise ValueError("质量必须大于0")

    def calculate_added_mass(self, frequency: float) -> float:
        radius = self.structure_params.buoy_radius
        draft = self.structure_params.draft

        added_mass_heave = (2 / 3) * self.WATER_DENSITY * np.pi * radius ** 3

        omega = 2 * np.pi * frequency
        k = omega ** 2 / self.GRAVITY
        kh = k * self.wave_params.water_depth

        added_mass_freq = added_mass_heave * (1 + 2 * np.exp(-k * draft) * np.sin(kh) / np.sinh(kh))

        return added_mass_freq

    def calculate_radiation_damping(self, frequency: float) -> float:
        radius = self.structure_params.buoy_radius
        draft = self.structure_params.draft

        omega = 2 * np.pi * frequency
        k = omega ** 2 / self.GRAVITY
        kh = k * self.wave_params.water_depth

        damping_heave = (np.pi * self.WATER_DENSITY * radius ** 4 * omega ** 2) / \
                        (4 * self.GRAVITY) * (1 + np.exp(-2 * k * draft))

        viscous_damping = 0.5 * self.WATER_DENSITY * np.pi * radius ** 2 * \
                          self.structure_params.damping_coefficient / self.structure_params.mass

        radiation_damping = damping_heave + viscous_damping

        return radiation_damping

    def calculate_excitation_force(self, wave_field: WaveFieldResult) -> np.ndarray:
        radius = self.structure_params.buoy_radius
        draft = self.structure_params.draft

        wave_elevation = wave_field.wave_elevation
        wave_velocity = wave_field.wave_velocity
        wave_acceleration = wave_field.wave_acceleration

        Froude_Krylov_force = self.WATER_DENSITY * self.GRAVITY * np.pi * radius ** 2 * wave_elevation

        diffraction_force = -self.WATER_DENSITY * np.pi * radius ** 2 * draft * wave_acceleration * 0.5

        excitation_force = Froude_Krylov_force + diffraction_force

        return excitation_force

    def calculate_radiation_force(self, wave_field: WaveFieldResult) -> np.ndarray:
        wave_acceleration = wave_field.wave_acceleration

        avg_freq = 1.0 / self.wave_params.peak_period
        added_mass = self.calculate_added_mass(avg_freq)
        radiation_damping = self.calculate_radiation_damping(avg_freq)

        inertia_force = -added_mass * wave_acceleration

        time_step = self.wave_params.time_step
        velocity = np.zeros_like(wave_acceleration)
        for i in range(1, len(wave_acceleration)):
            velocity[i] = velocity[i - 1] + wave_acceleration[i] * time_step

        damping_force = -radiation_damping * velocity

        radiation_force = inertia_force + damping_force

        return radiation_force

    def calculate_hydrostatic_force(self, wave_field: WaveFieldResult) -> np.ndarray:
        radius = self.structure_params.buoy_radius
        stiffness = self.structure_params.stiffness_coefficient

        wave_elevation = wave_field.wave_elevation

        hydrostatic_force = -stiffness * wave_elevation

        buoyancy_force = self.WATER_DENSITY * self.GRAVITY * np.pi * radius ** 2 * wave_elevation

        total_hydrostatic = hydrostatic_force + buoyancy_force

        return total_hydrostatic

    def calculate_total_hydro_force(self, wave_field: WaveFieldResult) -> np.ndarray:
        excitation_force = self.calculate_excitation_force(wave_field)
        radiation_force = self.calculate_radiation_force(wave_field)
        hydrostatic_force = self.calculate_hydrostatic_force(wave_field)

        total_force = excitation_force + radiation_force + hydrostatic_force

        return total_force

    def calculate_morison_force(self, wave_field: WaveFieldResult) -> np.ndarray:
        radius = self.structure_params.buoy_radius
        drag_coefficient = 0.7
        mass_coefficient = 2.0

        wave_velocity = wave_field.wave_velocity
        wave_acceleration = wave_field.wave_acceleration

        drag_force = 0.5 * self.WATER_DENSITY * drag_coefficient * \
                     np.pi * radius ** 2 * wave_velocity * np.abs(wave_velocity)

        inertia_force = self.WATER_DENSITY * mass_coefficient * \
                        (np.pi * radius ** 2 * self.structure_params.draft) * wave_acceleration

        morison_force = drag_force + inertia_force

        return morison_force

    def run(self, wave_field: WaveFieldResult) -> HydroLoadResult:
        excitation_force = self.calculate_excitation_force(wave_field)
        radiation_force = self.calculate_radiation_force(wave_field)
        hydrostatic_force = self.calculate_hydrostatic_force(wave_field)
        total_hydro_force = self.calculate_total_hydro_force(wave_field)

        avg_freq = 1.0 / self.wave_params.peak_period
        added_mass = self.calculate_added_mass(avg_freq)
        radiation_damping = self.calculate_radiation_damping(avg_freq)

        return HydroLoadResult(
            time=wave_field.time,
            excitation_force=excitation_force,
            radiation_force=radiation_force,
            hydrostatic_force=hydrostatic_force,
            total_hydro_force=total_hydro_force,
            added_mass=added_mass,
            radiation_damping=radiation_damping
        )


def calculate_hydro_load(
    wave_params: WaveParameters,
    structure_params: StructureParameters,
    wave_field: WaveFieldResult
) -> HydroLoadResult:
    calculator = HydroLoadCalculator(wave_params, structure_params)
    return calculator.run(wave_field)
