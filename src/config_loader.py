"""
波浪能发电仿真系统 - 配置加载器

从YAML配置文件加载仿真参数。
"""

import yaml
import os
from typing import Optional
from .models import (
    WaveParameters,
    StructureParameters,
    PowerSystemParameters,
    SchedulingParameters,
    ReportParameters,
    WaveSpectrumType,
    DeviceType,
    SchedulingStrategy,
    ReportFormat
)


class ConfigLoader:
    """
    配置加载器

    从YAML配置文件加载所有仿真参数。
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config.yaml"
            )
        self.config_path = config_path
        self._config = None

    def load(self) -> dict:
        with open(self.config_path, 'r', encoding='utf-8') as f:
            self._config = yaml.safe_load(f)
        return self._config

    def get_wave_parameters(self) -> WaveParameters:
        if self._config is None:
            self.load()

        wave_config = self._config.get('wave', {})
        return WaveParameters(
            spectrum_type=WaveSpectrumType(wave_config.get('spectrum_type', 'JONSWAP')),
            significant_wave_height=wave_config.get('significant_wave_height', 2.5),
            peak_period=wave_config.get('peak_period', 8.0),
            gamma=wave_config.get('gamma', 3.3),
            wave_direction=wave_config.get('wave_direction', 0.0),
            directional_spreading=wave_config.get('directional_spreading', 30.0),
            water_depth=wave_config.get('water_depth', 50.0),
            simulation_duration=wave_config.get('simulation_duration', 600.0),
            time_step=wave_config.get('time_step', 0.1)
        )

    @staticmethod
    def _to_float(value, default=0.0):
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                return default
        return float(value) if value is not None else default

    def get_structure_parameters(self) -> StructureParameters:
        if self._config is None:
            self.load()

        struct_config = self._config.get('structure', {})
        return StructureParameters(
            device_type=DeviceType(struct_config.get('device_type', 'point_absorber')),
            buoy_radius=self._to_float(struct_config.get('buoy_radius'), 5.0),
            draft=self._to_float(struct_config.get('draft'), 3.0),
            mass=self._to_float(struct_config.get('mass'), 50000.0),
            damping_coefficient=self._to_float(struct_config.get('damping_coefficient'), 2000.0),
            stiffness_coefficient=self._to_float(struct_config.get('stiffness_coefficient'), 1500.0),
            pto_damping=self._to_float(struct_config.get('pto_damping'), 1500.0),
            yield_strength=self._to_float(struct_config.get('yield_strength'), 2.5e8),
            elastic_modulus=self._to_float(struct_config.get('elastic_modulus'), 2.1e11),
            fatigue_strength_coefficient=self._to_float(struct_config.get('fatigue_strength_coefficient'), 1.5e8),
            sn_curve_slope=self._to_float(struct_config.get('sn_curve_slope'), 4.0),
            moment_of_inertia=self._to_float(struct_config.get('moment_of_inertia'), 0.05)
        )

    def get_power_system_parameters(self) -> PowerSystemParameters:
        if self._config is None:
            self.load()

        power_config = self._config.get('power_system', {})
        return PowerSystemParameters(
            pto_efficiency=power_config.get('pto_efficiency', 0.85),
            generator_efficiency=power_config.get('generator_efficiency', 0.92),
            transmission_efficiency=power_config.get('transmission_efficiency', 0.90),
            rated_power=power_config.get('rated_power', 50000.0),
            cut_in_speed=power_config.get('cut_in_speed', 0.1),
            cut_out_speed=power_config.get('cut_out_speed', 5.0)
        )

    def get_scheduling_parameters(self) -> SchedulingParameters:
        if self._config is None:
            self.load()

        sched_config = self._config.get('scheduling', {})
        return SchedulingParameters(
            strategy=SchedulingStrategy(sched_config.get('strategy', 'load_balanced')),
            max_tasks_per_node=sched_config.get('max_tasks_per_node', 4),
            task_timeout=sched_config.get('task_timeout', 3600.0)
        )

    def get_report_parameters(self) -> ReportParameters:
        if self._config is None:
            self.load()

        report_config = self._config.get('report', {})
        return ReportParameters(
            output_format=ReportFormat(report_config.get('output_format', 'html')),
            output_dir=report_config.get('output_dir', './simulation_results'),
            include_fatigue_analysis=report_config.get('include_fatigue_analysis', True),
            include_stress_cloud=report_config.get('include_stress_cloud', True),
            include_power_curve=report_config.get('include_power_curve', True)
        )


def load_config(config_path: Optional[str] = None) -> ConfigLoader:
    loader = ConfigLoader(config_path)
    loader.load()
    return loader
