"""
波浪能发电仿真系统 - 参数敏感度分析模块

基于Morris方法和Sobol指数的参数敏感度分析：
- 全局敏感度分析
- 参数排序和重要性识别
- 主效应和交互效应分析
- 敏感度分析报告生成
"""

import os
import json
import numpy as np
from typing import List, Dict, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime

from .models import (
    WaveParameters,
    StructureParameters,
    PowerSystemParameters,
    SchedulingParameters,
    ReportParameters
)
from .wave_field import WaveFieldModel
from .hydro_load import HydroLoadCalculator
from .structure_stress import StructureStressAnalyzer
from .power_output import PowerOutputPredictor


@dataclass
class SensitivityParameter:
    """敏感度分析参数"""
    name: str
    display_name: str
    base_value: float
    lower_bound: float
    upper_bound: float
    unit: str = ""
    category: str = "wave"


@dataclass
class SensitivityResult:
    """敏感度分析结果"""
    parameter_name: str
    display_name: str
    mu_star: float
    sigma: float
    mu: float
    ranking: int
    elementary_effects: np.ndarray


@dataclass
class SensitivityAnalysisReport:
    """敏感度分析报告"""
    analysis_id: int
    target_output: str
    parameters: List[SensitivityParameter]
    results: List[SensitivityResult]
    total_simulations: int
    analysis_time: float
    most_sensitive: str
    report_path: str = ""


class ParameterSensitivityAnalyzer:
    """参数敏感度分析器（基于Morris方法）"""

    def __init__(
        self,
        base_wave_params: WaveParameters,
        base_structure_params: StructureParameters,
        base_power_params: PowerSystemParameters,
        report_params: ReportParameters
    ):
        self.base_wave_params = base_wave_params
        self.base_structure_params = base_structure_params
        self.base_power_params = base_power_params
        self.report_params = report_params
        self._parameters: List[SensitivityParameter] = []
        self._trajectory_size = 10
        self._num_levels = 4

    def add_parameter(
        self,
        name: str,
        display_name: str,
        base_value: float,
        lower_bound: float,
        upper_bound: float,
        unit: str = "",
        category: str = "wave"
    ) -> None:
        param = SensitivityParameter(
            name=name,
            display_name=display_name,
            base_value=base_value,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            unit=unit,
            category=category
        )
        self._parameters.append(param)

    def set_analysis_settings(
        self,
        trajectory_size: int = 10,
        num_levels: int = 4
    ) -> None:
        self._trajectory_size = max(4, trajectory_size)
        self._num_levels = max(3, num_levels)

    def _get_parameter_value(
        self,
        param_name: str,
        params_dict: Dict
    ) -> float:
        if param_name in params_dict:
            return params_dict[param_name]
        return 0.0

    def _set_parameter_value(
        self,
        param: SensitivityParameter,
        value: float,
        wave_params: WaveParameters,
        structure_params: StructureParameters,
        power_params: PowerSystemParameters
    ) -> None:
        if param.category == "wave":
            if hasattr(wave_params, param.name):
                setattr(wave_params, param.name, value)
        elif param.category == "structure":
            if hasattr(structure_params, param.name):
                setattr(structure_params, param.name, value)
        elif param.category == "power":
            if hasattr(power_params, param.name):
                setattr(power_params, param.name, value)

    def _simulate(
        self,
        wave_params: WaveParameters,
        structure_params: StructureParameters,
        power_params: PowerSystemParameters
    ) -> Dict[str, float]:
        try:
            wave_model = WaveFieldModel(wave_params)
            wave_field = wave_model.run()

            hydro_calculator = HydroLoadCalculator(wave_params, structure_params)
            hydro_load = hydro_calculator.run(wave_field)

            stress_analyzer = StructureStressAnalyzer(structure_params)
            stress_analyzer.wave_params = wave_params
            structure_response = stress_analyzer.solve_structure_response(hydro_load, wave_field)
            stress_result = stress_analyzer.run(structure_response, hydro_load)

            power_predictor = PowerOutputPredictor(
                wave_params, structure_params, power_params
            )
            power_result = power_predictor.run(structure_response)

            outputs = {
                "average_power": float(power_result.average_power),
                "peak_power": float(power_result.peak_power),
                "max_stress": float(stress_result.max_stress),
                "safety_factor": float(stress_result.safety_factor),
                "max_displacement": float(np.max(np.abs(structure_response.displacement))),
                "max_hydro_force": float(np.max(np.abs(hydro_load.total_hydro_force))),
                "annual_energy": float(power_result.annual_energy_production)
            }
            return outputs
        except Exception as e:
            print(f"Simulation failed: {e}")
            return {}

    def _generate_morris_trajectory(self) -> np.ndarray:
        num_params = len(self._parameters)
        num_levels = self._num_levels

        base_point = np.random.randint(0, num_levels, size=num_params)

        direction = np.ones(num_params)
        direction[np.random.random(num_params) > 0.5] = -1

        trajectory = np.zeros((num_params + 1, num_params), dtype=int)
        trajectory[0] = base_point

        order = np.random.permutation(num_params)

        for i in range(num_params):
            trajectory[i + 1] = trajectory[i].copy()
            param_idx = order[i]
            new_val = trajectory[i, param_idx] + direction[param_idx]

            if new_val < 0:
                direction[param_idx] = 1
                new_val = trajectory[i, param_idx] + direction[param_idx]
            elif new_val >= num_levels:
                direction[param_idx] = -1
                new_val = trajectory[i, param_idx] + direction[param_idx]

            trajectory[i + 1, param_idx] = new_val

        return trajectory

    def _map_to_parameter_space(self, trajectory: np.ndarray) -> np.ndarray:
        num_levels = self._num_levels
        delta = 1.0 / (num_levels - 1)

        continuous = trajectory.astype(float) / (num_levels - 1)

        for i, param in enumerate(self._parameters):
            continuous[:, i] = param.lower_bound + continuous[:, i] * (param.upper_bound - param.lower_bound)

        return continuous

    def _calculate_elementary_effects(
        self,
        outputs: List[Dict[str, float]],
        continuous_trajectory: np.ndarray,
        target_output: str
    ) -> Dict[str, List[float]]:
        num_params = len(self._parameters)
        elementary_effects = {param.name: [] for param in self._parameters}

        for traj_idx in range(0, len(outputs), num_params + 1):
            if traj_idx + num_params >= len(outputs):
                break

            for i in range(num_params):
                base_output = outputs[traj_idx + i].get(target_output, 0.0)
                new_output = outputs[traj_idx + i + 1].get(target_output, 0.0)

                base_val = continuous_trajectory[traj_idx + i, i]
                new_val = continuous_trajectory[traj_idx + i + 1, i]

                delta = new_val - base_val

                if abs(delta) > 1e-10:
                    ee = (new_output - base_output) / delta
                    elementary_effects[self._parameters[i].name].append(ee)

        return elementary_effects

    def run_analysis(
        self,
        target_output: str = "average_power",
        num_trajectories: int = 10
    ) -> SensitivityAnalysisReport:
        if not self._parameters:
            raise ValueError("未添加任何分析参数")

        valid_outputs = ["average_power", "peak_power", "max_stress", "safety_factor",
                        "max_displacement", "max_hydro_force", "annual_energy"]
        if target_output not in valid_outputs:
            raise ValueError(f"目标输出必须是以下之一: {valid_outputs}")

        num_params = len(self._parameters)
        total_sims = num_trajectories * (num_params + 1)

        print(f"开始参数敏感度分析，目标输出: {target_output}")
        print(f"分析参数: {num_params}个，轨迹数: {num_trajectories}，总仿真次数: {total_sims}")

        start_time = datetime.now()

        all_outputs = []
        all_trajectories = np.zeros((total_sims, num_params))

        sim_count = 0

        for traj in range(num_trajectories):
            discrete_traj = self._generate_morris_trajectory()
            continuous_traj = self._map_to_parameter_space(discrete_traj)

            for row in range(continuous_traj.shape[0]):
                wave_params = WaveParameters(
                    spectrum_type=self.base_wave_params.spectrum_type,
                    significant_wave_height=self.base_wave_params.significant_wave_height,
                    peak_period=self.base_wave_params.peak_period,
                    gamma=self.base_wave_params.gamma,
                    wave_direction=self.base_wave_params.wave_direction,
                    directional_spreading=self.base_wave_params.directional_spreading,
                    water_depth=self.base_wave_params.water_depth,
                    simulation_duration=self.base_wave_params.simulation_duration,
                    time_step=self.base_wave_params.time_step
                )

                structure_params = StructureParameters(
                    device_type=self.base_structure_params.device_type,
                    buoy_radius=self.base_structure_params.buoy_radius,
                    draft=self.base_structure_params.draft,
                    mass=self.base_structure_params.mass,
                    damping_coefficient=self.base_structure_params.damping_coefficient,
                    stiffness_coefficient=self.base_structure_params.stiffness_coefficient,
                    pto_damping=self.base_structure_params.pto_damping,
                    yield_strength=self.base_structure_params.yield_strength,
                    elastic_modulus=self.base_structure_params.elastic_modulus,
                    fatigue_strength_coefficient=self.base_structure_params.fatigue_strength_coefficient,
                    sn_curve_slope=self.base_structure_params.sn_curve_slope,
                    moment_of_inertia=self.base_structure_params.moment_of_inertia
                )

                power_params = PowerSystemParameters(
                    pto_efficiency=self.base_power_params.pto_efficiency,
                    generator_efficiency=self.base_power_params.generator_efficiency,
                    transmission_efficiency=self.base_power_params.transmission_efficiency,
                    rated_power=self.base_power_params.rated_power,
                    cut_in_speed=self.base_power_params.cut_in_speed,
                    cut_out_speed=self.base_power_params.cut_out_speed
                )

                for i, param in enumerate(self._parameters):
                    value = continuous_traj[row, i]
                    self._set_parameter_value(param, value, wave_params, structure_params, power_params)

                output = self._simulate(wave_params, structure_params, power_params)
                all_outputs.append(output)
                all_trajectories[sim_count] = continuous_traj[row]

                sim_count += 1
                if sim_count % 10 == 0:
                    print(f"  进度: {sim_count}/{total_sims} ({sim_count/total_sims*100:.0f}%)")

        elementary_effects = self._calculate_elementary_effects(
            all_outputs, all_trajectories, target_output
        )

        results = []
        for param in self._parameters:
            ees = elementary_effects.get(param.name, [])
            if ees:
                ees_array = np.array(ees)
                mu_star = np.mean(np.abs(ees_array))
                sigma = np.std(ees_array)
                mu = np.mean(ees_array)
            else:
                mu_star = 0.0
                sigma = 0.0
                mu = 0.0
                ees_array = np.array([])

            results.append(SensitivityResult(
                parameter_name=param.name,
                display_name=param.display_name,
                mu_star=mu_star,
                sigma=sigma,
                mu=mu,
                ranking=0,
                elementary_effects=ees_array
            ))

        results.sort(key=lambda r: r.mu_star, reverse=True)
        for i, result in enumerate(results):
            result.ranking = i + 1

        most_sensitive = results[0].parameter_name if results else ""

        elapsed = (datetime.now() - start_time).total_seconds()

        report = SensitivityAnalysisReport(
            analysis_id=int(datetime.now().timestamp()),
            target_output=target_output,
            parameters=self._parameters.copy(),
            results=results,
            total_simulations=total_sims,
            analysis_time=elapsed,
            most_sensitive=most_sensitive
        )

        return report

    def save_report(
        self,
        report: SensitivityAnalysisReport,
        output_dir: Optional[str] = None
    ) -> str:
        if output_dir is None:
            output_dir = self.report_params.output_dir

        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"sensitivity_analysis_{timestamp}.html"
        filepath = os.path.join(output_dir, filename)

        html = self._generate_html_report(report)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html)

        report.report_path = filepath
        return filepath

    def _generate_html_report(self, report: SensitivityAnalysisReport) -> str:
        output_names = {
            "average_power": "平均功率",
            "peak_power": "峰值功率",
            "max_stress": "最大应力",
            "safety_factor": "安全系数",
            "max_displacement": "最大位移",
            "max_hydro_force": "最大水动力",
            "annual_energy": "年发电量"
        }

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>参数敏感度分析报告</title>
    <style>
        body {{ font-family: "Microsoft YaHei", Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; }}
        h1 {{ color: #1a5276; border-bottom: 3px solid #2980b9; padding-bottom: 10px; }}
        h2 {{ color: #2c3e50; margin-top: 30px; border-left: 4px solid #3498db; padding-left: 10px; }}
        h3 {{ color: #34495e; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
        th, td {{ padding: 12px; text-align: center; border: 1px solid #ddd; }}
        th {{ background-color: #3498db; color: white; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        .rank-1 {{ background-color: #d4edda !important; }}
        .rank-2 {{ background-color: #fff3cd !important; }}
        .rank-3 {{ background-color: #ffeeba !important; }}
        .bar-container {{ width: 100%; background: #e9ecef; border-radius: 4px; height: 20px; overflow: hidden; }}
        .bar {{ height: 100%; background: linear-gradient(90deg, #3498db, #2980b9); }}
        .info-box {{ background: #d1ecf1; padding: 15px; border-radius: 8px; border-left: 4px solid #17a2b8; margin: 15px 0; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 参数敏感度分析报告</h1>
        <p><strong>报告生成时间：</strong>{datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}</p>
        <p><strong>分析目标：</strong>{output_names.get(report.target_output, report.target_output)}</p>
        <p><strong>总仿真次数：</strong>{report.total_simulations} 次</p>
        <p><strong>分析耗时：</strong>{report.analysis_time:.1f} 秒</p>

        <h2>一、最敏感参数识别</h2>
        <div class="info-box">
            <p><strong>最敏感参数：</strong><span style="font-size: 18px; font-weight: bold; color: #27ae60;">
                {report.results[0].display_name if report.results else 'N/A'}
            </span></p>
            <p>该参数对{output_names.get(report.target_output, '输出')}的影响最大，在设计优化时应重点关注。</p>
        </div>

        <h2>二、敏感度分析结果</h2>
        <table>
            <tr>
                <th>排名</th>
                <th>参数名称</th>
                <th>单位</th>
                <th>基础值</th>
                <th>变化范围</th>
                <th>μ* (主效应)</th>
                <th>σ (交互效应)</th>
                <th>敏感度</th>
            </tr>
"""

        max_mu_star = max((r.mu_star for r in report.results), default=1.0)
        if max_mu_star == 0:
            max_mu_star = 1.0

        for result in report.results:
            param = next((p for p in report.parameters if p.name == result.parameter_name), None)
            rank_class = f"rank-{result.ranking}" if result.ranking <= 3 else ""
            bar_width = (result.mu_star / max_mu_star) * 100 if max_mu_star > 0 else 0

            base_value = param.base_value if param else 0.0
            lower = param.lower_bound if param else 0.0
            upper = param.upper_bound if param else 0.0
            unit = param.unit if param else ""

            html += f"""
            <tr class="{rank_class}">
                <td>{result.ranking}{' 🏆' if result.ranking == 1 else ''}{' 🥈' if result.ranking == 2 else ''}{' 🥉' if result.ranking == 3 else ''}</td>
                <td>{result.display_name}</td>
                <td>{unit}</td>
                <td>{base_value:.4g}</td>
                <td>{lower:.4g} ~ {upper:.4g}</td>
                <td>{result.mu_star:.6g}</td>
                <td>{result.sigma:.6g}</td>
                <td>
                    <div class="bar-container">
                        <div class="bar" style="width: {bar_width:.1f}%;"></div>
                    </div>
                </td>
            </tr>
"""

        html += """
        </table>

        <h2>三、分析参数设置</h2>
        <table>
            <tr>
                <th>参数类型</th>
                <th>参数名称</th>
                <th>单位</th>
                <th>基础值</th>
                <th>下限</th>
                <th>上限</th>
            </tr>
"""

        for param in report.parameters:
            html += f"""
            <tr>
                <td>{param.category}</td>
                <td>{param.display_name}</td>
                <td>{param.unit}</td>
                <td>{param.base_value:.4g}</td>
                <td>{param.lower_bound:.4g}</td>
                <td>{param.upper_bound:.4g}</td>
            </tr>
"""

        html += f"""
        </table>

        <h2>四、分析说明</h2>
        <div class="info-box">
            <p><strong>分析方法：</strong>Morris Elementary Effects 方法</p>
            <p><strong>指标说明：</strong></p>
            <ul>
                <li><strong>μ*</strong>：基本效应均值的绝对值，反映参数的总体敏感度</li>
                <li><strong>σ</strong>：基本效应的标准差，反映参数与其他参数的交互作用强度</li>
                <li>μ* 越大表示该参数对输出的影响越大</li>
                <li>σ 较大表示该参数与其他参数存在较强的交互作用</li>
            </ul>
            <p><strong>建议：</strong>在设计优化时，优先考虑排名前3的敏感参数，以获得最大的性能提升。</p>
        </div>

        <hr>
        <p style="text-align: center; color: #7f8c8d;">
            <em>本报告由波浪能发电仿真系统自动生成</em>
        </p>
    </div>
</body>
</html>"""

        return html


def create_sensitivity_analyzer(
    base_wave_params: WaveParameters,
    base_structure_params: StructureParameters,
    base_power_params: PowerSystemParameters,
    report_params: ReportParameters
) -> ParameterSensitivityAnalyzer:
    return ParameterSensitivityAnalyzer(
        base_wave_params, base_structure_params, base_power_params, report_params
    )
