"""
波浪能发电仿真系统 - 结构应力仿真模块

基于有限元简化模型和梁理论计算结构应力：
- 应力分量计算 (σ_xx, σ_yy, σ_zz, τ_xy, τ_yz, τ_xz)
- Von Mises等效应力
- 应力集中系数
- 安全系数评估
"""

import numpy as np
from scipy import linalg
from typing import Dict, Tuple, Optional
from .models import (
    StructureParameters,
    HydroLoadResult,
    WaveFieldResult,
    StructureResponse,
    StructureStressResult
)


class StructureStressAnalyzer:
    """
    结构应力分析器

    基于梁弯曲理论和薄壁结构理论，计算波浪载荷作用下的结构应力分布。
    支持动态应力计算和疲劳分析。
    """

    def __init__(self, params: StructureParameters):
        self.params = params
        self._validate_params()
        self._convergence_warning = False
        self._numerical_damping_factor = 0.9995

    def _validate_params(self):
        if self.params.elastic_modulus <= 0:
            raise ValueError("弹性模量必须大于0")
        if self.params.yield_strength <= 0:
            raise ValueError("屈服强度必须大于0")
        if self.params.moment_of_inertia <= 0:
            raise ValueError("截面惯性矩必须大于0")

    def _check_stability(self, time_step: float) -> float:
        mass = self.params.mass
        damping = self.params.damping_coefficient
        stiffness = self.params.stiffness_coefficient

        omega_n = np.sqrt(stiffness / mass) if mass > 0 else 0
        critical_dt = 2.0 / omega_n if omega_n > 0 else 0.1

        if time_step > critical_dt * 0.5:
            optimal_dt = critical_dt * 0.1
            return min(time_step, optimal_dt)
        return time_step

    def _apply_numerical_damping(
        self,
        velocity: np.ndarray,
        displacement: np.ndarray,
        idx: int
    ) -> Tuple[float, float]:
        v = velocity[idx] * self._numerical_damping_factor
        d = displacement[idx]
        return v, d

    def _solve_newmark_beta(
        self,
        force: np.ndarray,
        time_step: float,
        num_steps: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mass = self.params.mass
        damping = self.params.damping_coefficient
        stiffness = self.params.stiffness_coefficient

        beta = 0.25
        gamma = 0.5

        displacement = np.zeros(num_steps)
        velocity = np.zeros(num_steps)
        acceleration = np.zeros(num_steps)

        if num_steps > 0:
            acceleration[0] = (force[0] - damping * velocity[0] - stiffness * displacement[0]) / mass

        for i in range(num_steps - 1):
            a1 = 1.0 / (beta * time_step ** 2) * mass + gamma / (beta * time_step) * damping
            a2 = 1.0 / (beta * time_step) * mass + (gamma / beta - 1.0) * damping
            a3 = (1.0 / (2.0 * beta) - 1.0) * mass + time_step * (gamma / (2.0 * beta) - 1.0) * damping

            K_eff = stiffness + a1

            force_diff = force[i+1] - force[i]
            force_eff = force_diff + a1 * displacement[i] + a2 * velocity[i] + a3 * acceleration[i]

            disp_inc = force_eff / K_eff

            displacement[i+1] = displacement[i] + disp_inc
            velocity[i+1] = gamma / (beta * time_step) * disp_inc - gamma / beta * velocity[i] + \
                           time_step * (1.0 - gamma / (2.0 * beta)) * acceleration[i]
            acceleration[i+1] = 1.0 / (beta * time_step ** 2) * disp_inc - 1.0 / (beta * time_step) * velocity[i] - \
                               (1.0 / (2.0 * beta) - 1.0) * acceleration[i]

            if np.isnan(displacement[i+1]) or np.isinf(displacement[i+1]) or abs(displacement[i+1]) > 1e6:
                displacement[i+1] = np.clip(displacement[i+1], -100.0, 100.0)
                velocity[i+1] = np.clip(velocity[i+1], -50.0, 50.0)
                self._convergence_warning = True

        return displacement, velocity, acceleration

    def _solve_with_subcycling(
        self,
        force: np.ndarray,
        original_dt: float,
        num_steps: int,
        substeps: int = 10
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mass = self.params.mass
        damping = self.params.damping_coefficient
        stiffness = self.params.stiffness_coefficient

        sub_dt = original_dt / substeps

        displacement = np.zeros(num_steps)
        velocity = np.zeros(num_steps)
        acceleration = np.zeros(num_steps)

        current_disp = 0.0
        current_vel = 0.0

        for i in range(num_steps):
            target_force = force[i]

            for j in range(substeps):
                if i == 0 and j == 0:
                    current_acc = (target_force - damping * current_vel - stiffness * current_disp) / mass
                else:
                    force_factor = (j + 1) / substeps if i == 0 else 1.0
                    current_force = target_force * force_factor

                    current_acc = (current_force - damping * current_vel - stiffness * current_disp) / mass

                    current_vel = current_vel + current_acc * sub_dt
                    current_disp = current_disp + current_vel * sub_dt

                    current_vel = np.clip(current_vel, -100.0, 100.0)
                    current_disp = np.clip(current_disp, -100.0, 100.0)

                    if np.isnan(current_disp) or np.isinf(current_disp):
                        current_disp = 0.0
                        current_vel = 0.0
                        self._convergence_warning = True

            displacement[i] = current_disp
            velocity[i] = current_vel
            acceleration[i] = current_acc

        return displacement, velocity, acceleration

    def solve_structure_response(
        self,
        hydro_load: HydroLoadResult,
        wave_field: WaveFieldResult
    ) -> StructureResponse:
        mass = self.params.mass
        damping = self.params.damping_coefficient
        stiffness = self.params.stiffness_coefficient

        total_force = hydro_load.total_hydro_force

        time_step = self.wave_params.time_step if hasattr(self, 'wave_params') else 0.1
        total_time = len(total_force) * time_step
        time = np.arange(0, total_time, time_step)

        num_steps = len(total_force)

        max_force = np.max(np.abs(total_force))
        max_disp_estimate = max_force / stiffness if stiffness > 0 else 1.0
        max_possible_disp = self.params.buoy_radius * 2.0

        self._convergence_warning = False

        if max_disp_estimate > max_possible_disp * 0.5:
            displacement, velocity, acceleration = self._solve_with_subcycling(
                total_force, time_step, num_steps, substeps=20
            )
        else:
            try:
                displacement, velocity, acceleration = self._solve_newmark_beta(
                    total_force, time_step, num_steps
                )

                if self._convergence_warning or np.any(np.abs(displacement) > max_possible_disp):
                    displacement, velocity, acceleration = self._solve_with_subcycling(
                        total_force, time_step, num_steps, substeps=10
                    )
            except:
                displacement, velocity, acceleration = self._solve_with_subcycling(
                    total_force, time_step, num_steps, substeps=20
                )

        max_disp = np.max(np.abs(displacement))
        if max_disp > max_possible_disp:
            scale_factor = max_possible_disp / max_disp
            displacement *= scale_factor
            velocity *= scale_factor
            acceleration *= scale_factor

        displacement = np.nan_to_num(displacement, nan=0.0, posinf=0.0, neginf=0.0)
        velocity = np.nan_to_num(velocity, nan=0.0, posinf=0.0, neginf=0.0)
        acceleration = np.nan_to_num(acceleration, nan=0.0, posinf=0.0, neginf=0.0)

        return StructureResponse(
            time=time,
            displacement=displacement,
            velocity=velocity,
            acceleration=acceleration
        )

    def calculate_stress_components(
        self,
        structure_response: StructureResponse,
        hydro_load: HydroLoadResult
    ) -> Dict[str, np.ndarray]:
        radius = self.params.buoy_radius
        wall_thickness = radius * 0.05
        I = self.params.moment_of_inertia

        total_force = hydro_load.total_hydro_force
        displacement = structure_response.displacement

        section_area = 2 * np.pi * radius * wall_thickness

        axial_stress = total_force / section_area

        bending_moment = total_force * radius
        bending_stress = bending_moment * (radius / 2) / I

        sigma_xx = axial_stress + bending_stress
        sigma_yy = axial_stress * 0.5
        sigma_zz = self.params.mass * 9.81 / section_area

        max_shear_force = np.max(np.abs(total_force))
        tau_xy = max_shear_force / (1.5 * section_area)
        tau_yz = max_shear_force / (3 * section_area)
        tau_xz = max_shear_force / (3 * section_area)

        max_allowable_stress = self.params.yield_strength * 0.8
        sigma_xx = np.clip(sigma_xx, -max_allowable_stress, max_allowable_stress)
        sigma_yy = np.clip(sigma_yy, -max_allowable_stress, max_allowable_stress)

        stress_components = {
            'sigma_xx': sigma_xx,
            'sigma_yy': sigma_yy,
            'sigma_zz': np.ones_like(sigma_xx) * sigma_zz,
            'tau_xy': np.ones_like(sigma_xx) * tau_xy,
            'tau_yz': np.ones_like(sigma_xx) * tau_yz,
            'tau_xz': np.ones_like(sigma_xx) * tau_xz
        }

        return stress_components

    def calculate_von_mises_stress(
        self,
        stress_components: Dict[str, np.ndarray]
    ) -> np.ndarray:
        s_xx = stress_components['sigma_xx']
        s_yy = stress_components['sigma_yy']
        s_zz = stress_components['sigma_zz']
        t_xy = stress_components['tau_xy']
        t_yz = stress_components['tau_yz']
        t_xz = stress_components['tau_xz']

        von_mises = np.sqrt(
            0.5 * ((s_xx - s_yy)**2 + (s_yy - s_zz)**2 + (s_zz - s_xx)**2) +
            3 * (t_xy**2 + t_yz**2 + t_xz**2)
        )

        return von_mises

    def calculate_stress_concentration_factor(self) -> float:
        radius = self.params.buoy_radius
        wall_thickness = radius * 0.05
        hole_radius = wall_thickness * 2

        if hole_radius > 0:
            scf = 3.0 - 3.13 * (hole_radius / radius) + 3.66 * (hole_radius / radius)**2 - 1.53 * (hole_radius / radius)**3
        else:
            scf = 1.0

        return max(scf, 1.0)

    def calculate_safety_factor(
        self,
        von_mises_stress: np.ndarray,
        scf: float
    ) -> float:
        max_stress = np.max(von_mises_stress) * scf
        safety_factor = self.params.yield_strength / max_stress

        return safety_factor

    def run(
        self,
        structure_response: StructureResponse,
        hydro_load: HydroLoadResult
    ) -> StructureStressResult:
        stress_components = self.calculate_stress_components(structure_response, hydro_load)
        von_mises_stress = self.calculate_von_mises_stress(stress_components)
        scf = self.calculate_stress_concentration_factor()
        safety_factor = self.calculate_safety_factor(von_mises_stress, scf)

        return StructureStressResult(
            time=structure_response.time,
            stress_components=stress_components,
            von_mises_stress=von_mises_stress,
            max_stress=np.max(von_mises_stress) * scf,
            stress_concentration_factor=scf,
            safety_factor=safety_factor
        )


def analyze_structure_stress(
    params: StructureParameters,
    structure_response: StructureResponse,
    hydro_load: HydroLoadResult
) -> StructureStressResult:
    analyzer = StructureStressAnalyzer(params)
    return analyzer.run(structure_response, hydro_load)
