"""
波浪能发电仿真系统 - 数据模型定义
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum
import numpy as np


class WaveSpectrumType(Enum):
    JONSWAP = "JONSWAP"
    PIERSON_MOSKOWITZ = "Pierson_Moskowitz"
    BRETSCHNEIDER = "Bretschneider"


class DeviceType(Enum):
    POINT_ABSORBER = "point_absorber"
    OSCILLATING_WATER_COLUMN = "oscillating_water_column"
    OVERTOPPING = "overtopping"


class SchedulingStrategy(Enum):
    ROUND_ROBIN = "round_robin"
    LOAD_BALANCED = "load_balanced"
    HIERARCHICAL = "hierarchical"


class ReportFormat(Enum):
    PDF = "pdf"
    HTML = "html"
    TXT = "txt"


@dataclass
class WaveParameters:
    spectrum_type: WaveSpectrumType = WaveSpectrumType.JONSWAP
    significant_wave_height: float = 2.5
    peak_period: float = 8.0
    gamma: float = 3.3
    wave_direction: float = 0.0
    directional_spreading: float = 30.0
    water_depth: float = 50.0
    simulation_duration: float = 600.0
    time_step: float = 0.1


@dataclass
class StructureParameters:
    device_type: DeviceType = DeviceType.POINT_ABSORBER
    buoy_radius: float = 5.0
    draft: float = 3.0
    mass: float = 50000.0
    damping_coefficient: float = 2000.0
    stiffness_coefficient: float = 1500.0
    pto_damping: float = 1500.0
    yield_strength: float = 2.5e8
    elastic_modulus: float = 2.1e11
    fatigue_strength_coefficient: float = 1.5e8
    sn_curve_slope: float = 4.0
    moment_of_inertia: float = 0.05


@dataclass
class PowerSystemParameters:
    pto_efficiency: float = 0.85
    generator_efficiency: float = 0.92
    transmission_efficiency: float = 0.90
    rated_power: float = 50000.0
    cut_in_speed: float = 0.1
    cut_out_speed: float = 5.0


@dataclass
class SchedulingParameters:
    strategy: SchedulingStrategy = SchedulingStrategy.LOAD_BALANCED
    max_tasks_per_node: int = 4
    task_timeout: float = 3600.0


@dataclass
class ReportParameters:
    output_format: ReportFormat = ReportFormat.HTML
    output_dir: str = "./simulation_results"
    include_fatigue_analysis: bool = True
    include_stress_cloud: bool = True
    include_power_curve: bool = True


@dataclass
class WaveFieldResult:
    time: np.ndarray
    wave_elevation: np.ndarray
    wave_velocity: np.ndarray
    wave_acceleration: np.ndarray
    frequency_spectrum: np.ndarray
    frequencies: np.ndarray
    wave_energy: float


@dataclass
class HydroLoadResult:
    time: np.ndarray
    excitation_force: np.ndarray
    radiation_force: np.ndarray
    hydrostatic_force: np.ndarray
    total_hydro_force: np.ndarray
    added_mass: float
    radiation_damping: float


@dataclass
class StructureResponse:
    time: np.ndarray
    displacement: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray


@dataclass
class StructureStressResult:
    time: np.ndarray
    stress_components: Dict[str, np.ndarray]
    von_mises_stress: np.ndarray
    max_stress: float
    stress_concentration_factor: float
    safety_factor: float


@dataclass
class PowerOutputResult:
    time: np.ndarray
    instantaneous_power: np.ndarray
    average_power: float
    peak_power: float
    capacity_factor: float
    annual_energy_production: float
    power_spectrum: np.ndarray
    frequencies: np.ndarray


@dataclass
class FatigueResult:
    stress_cycles: Dict[float, int]
    damage_rate: float
    fatigue_life: float
    cumulative_damage: float
    rainflow_cycles: List[Tuple[float, float]]


@dataclass
class SimulationResult:
    wave_params: WaveParameters
    structure_params: StructureParameters
    wave_field: WaveFieldResult
    hydro_load: HydroLoadResult
    structure_response: StructureResponse
    stress_result: StructureStressResult
    power_result: PowerOutputResult
    fatigue_result: Optional[FatigueResult] = None
    simulation_time: float = 0.0


@dataclass
class SimulationTask:
    task_id: int
    wave_params: WaveParameters
    structure_params: StructureParameters
    priority: int = 0
    status: str = "pending"
    result: Optional[SimulationResult] = None


@dataclass
class BatchSimulationResult:
    batch_id: int
    tasks: List[SimulationTask]
    total_simulation_time: float
    average_power: float
    power_matrix: np.ndarray
    annual_energy: float
    report_path: str = ""
