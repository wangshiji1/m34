"""
波浪能发电仿真系统 (Wave Energy Simulation System)

基于Python + MPI并行框架的波浪能发电装置仿真系统，
支持多海况批量仿真和分布式任务调度。
"""

from .models import (
    WaveSpectrumType,
    DeviceType,
    SchedulingStrategy,
    ReportFormat,
    WaveParameters,
    StructureParameters,
    PowerSystemParameters,
    SchedulingParameters,
    ReportParameters,
    WaveFieldResult,
    HydroLoadResult,
    StructureResponse,
    StructureStressResult,
    PowerOutputResult,
    FatigueResult,
    SimulationResult,
    SimulationTask,
    BatchSimulationResult
)

from .wave_field import WaveFieldModel, create_wave_field
from .hydro_load import HydroLoadCalculator, calculate_hydro_load
from .structure_stress import StructureStressAnalyzer, analyze_structure_stress
from .power_output import PowerOutputPredictor, predict_power_output
from .fatigue_analysis import FatigueAnalyzer, analyze_fatigue
from .task_scheduler import TaskScheduler, create_scheduler
from .simulation_manager import BatchSimulationManager, create_batch_manager
from .report_generator import OceanEngineeringReportGenerator, create_report_generator
from .config_loader import ConfigLoader, load_config

from .scheme_comparison import (
    StructureScheme,
    ComparisonResult,
    SchemeComparisonReport,
    StructureSchemeComparator,
    create_comparator
)

from .sensitivity_analysis import (
    SensitivityParameter,
    SensitivityResult,
    SensitivityAnalysisReport,
    ParameterSensitivityAnalyzer,
    create_sensitivity_analyzer
)

from .template_manager import (
    TemplateType,
    SimulationTemplate,
    ConfigurationTemplateManager,
    create_template_manager
)

__version__ = "1.1.0"
__all__ = [
    "WaveSpectrumType",
    "DeviceType",
    "SchedulingStrategy",
    "ReportFormat",
    "WaveParameters",
    "StructureParameters",
    "PowerSystemParameters",
    "SchedulingParameters",
    "ReportParameters",
    "WaveFieldResult",
    "HydroLoadResult",
    "StructureResponse",
    "StructureStressResult",
    "PowerOutputResult",
    "FatigueResult",
    "SimulationResult",
    "SimulationTask",
    "BatchSimulationResult",
    "WaveFieldModel",
    "create_wave_field",
    "HydroLoadCalculator",
    "calculate_hydro_load",
    "StructureStressAnalyzer",
    "analyze_structure_stress",
    "PowerOutputPredictor",
    "predict_power_output",
    "FatigueAnalyzer",
    "analyze_fatigue",
    "TaskScheduler",
    "create_scheduler",
    "BatchSimulationManager",
    "create_batch_manager",
    "OceanEngineeringReportGenerator",
    "create_report_generator",
    "ConfigLoader",
    "load_config",
    "StructureScheme",
    "ComparisonResult",
    "SchemeComparisonReport",
    "StructureSchemeComparator",
    "create_comparator",
    "SensitivityParameter",
    "SensitivityResult",
    "SensitivityAnalysisReport",
    "ParameterSensitivityAnalyzer",
    "create_sensitivity_analyzer",
    "TemplateType",
    "SimulationTemplate",
    "ConfigurationTemplateManager",
    "create_template_manager"
]
