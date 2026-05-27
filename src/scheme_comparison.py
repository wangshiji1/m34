"""
波浪能发电仿真系统 - 结构方案对比模块

支持多结构方案并行仿真和对比分析：
- 方案定义和管理
- 多方案并行仿真
- 载荷、功率、应力对比
- 综合评分和推荐
"""

import os
import json
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

from .models import (
    StructureParameters,
    WaveParameters,
    PowerSystemParameters,
    SchedulingParameters,
    ReportParameters,
    SimulationResult,
    SimulationTask
)
from .task_scheduler import TaskScheduler
from .wave_field import WaveFieldModel
from .hydro_load import HydroLoadCalculator
from .structure_stress import StructureStressAnalyzer
from .power_output import PowerOutputPredictor
from .fatigue_analysis import FatigueAnalyzer


@dataclass
class StructureScheme:
    """结构方案定义"""
    name: str
    description: str
    structure_params: StructureParameters
    power_params: Optional[PowerSystemParameters] = None
    tags: List[str] = field(default_factory=list)


@dataclass
class ComparisonResult:
    """对比结果"""
    scheme_name: str
    wave_height: float
    wave_period: float
    max_excitation_force: float
    max_radiation_force: float
    max_displacement: float
    max_stress: float
    safety_factor: float
    average_power: float
    peak_power: float
    annual_energy: float
    fatigue_life: float
    simulation_time: float


@dataclass
class SchemeComparisonReport:
    """方案对比报告"""
    comparison_id: int
    schemes: List[str]
    wave_conditions: List[Tuple[float, float]]
    results: List[ComparisonResult]
    best_scheme: str
    summary: Dict
    report_path: str = ""


class StructureSchemeComparator:
    """结构方案对比器"""

    def __init__(
        self,
        scheduling_params: SchedulingParameters,
        report_params: ReportParameters,
        base_power_params: PowerSystemParameters
    ):
        self.scheduling_params = scheduling_params
        self.report_params = report_params
        self.base_power_params = base_power_params
        self._schemes: List[StructureScheme] = []
        self._wave_conditions: List[Tuple[float, float]] = []
        self._base_wave_params: Optional[WaveParameters] = None

    def add_scheme(
        self,
        name: str,
        description: str,
        structure_params: StructureParameters,
        power_params: Optional[PowerSystemParameters] = None,
        tags: Optional[List[str]] = None
    ) -> None:
        scheme = StructureScheme(
            name=name,
            description=description,
            structure_params=structure_params,
            power_params=power_params,
            tags=tags or []
        )
        self._schemes.append(scheme)

    def set_wave_conditions(
        self,
        wave_conditions: List[Tuple[float, float]],
        base_wave_params: Optional[WaveParameters] = None
    ) -> None:
        self._wave_conditions = wave_conditions
        self._base_wave_params = base_wave_params

    def _create_wave_params(
        self,
        wave_height: float,
        wave_period: float
    ) -> WaveParameters:
        if self._base_wave_params is not None:
            return WaveParameters(
                spectrum_type=self._base_wave_params.spectrum_type,
                significant_wave_height=wave_height,
                peak_period=wave_period,
                gamma=self._base_wave_params.gamma,
                wave_direction=self._base_wave_params.wave_direction,
                directional_spreading=self._base_wave_params.directional_spreading,
                water_depth=self._base_wave_params.water_depth,
                simulation_duration=self._base_wave_params.simulation_duration,
                time_step=self._base_wave_params.time_step
            )
        else:
            return WaveParameters(
                significant_wave_height=wave_height,
                peak_period=wave_period
            )

    def _simulate_single_case(
        self,
        scheme: StructureScheme,
        wave_params: WaveParameters
    ) -> Optional[SimulationResult]:
        try:
            power_params = scheme.power_params or self.base_power_params

            wave_model = WaveFieldModel(wave_params)
            wave_field = wave_model.run()

            hydro_calculator = HydroLoadCalculator(wave_params, scheme.structure_params)
            hydro_load = hydro_calculator.run(wave_field)

            stress_analyzer = StructureStressAnalyzer(scheme.structure_params)
            stress_analyzer.wave_params = wave_params
            structure_response = stress_analyzer.solve_structure_response(hydro_load, wave_field)
            stress_result = stress_analyzer.run(structure_response, hydro_load)

            power_predictor = PowerOutputPredictor(
                wave_params, scheme.structure_params, power_params
            )
            power_result = power_predictor.run(structure_response)

            fatigue_analyzer = FatigueAnalyzer(scheme.structure_params)
            fatigue_result = fatigue_analyzer.run(stress_result)

            return SimulationResult(
                wave_params=wave_params,
                structure_params=scheme.structure_params,
                wave_field=wave_field,
                hydro_load=hydro_load,
                structure_response=structure_response,
                stress_result=stress_result,
                power_result=power_result,
                fatigue_result=fatigue_result
            )
        except Exception as e:
            print(f"Simulation failed for scheme {scheme.name}: {e}")
            return None

    def run_comparison(self) -> SchemeComparisonReport:
        if not self._schemes:
            raise ValueError("未添加任何结构方案")
        if not self._wave_conditions:
            raise ValueError("未设置海况条件")

        print(f"开始对比 {len(self._schemes)} 个方案，共 {len(self._wave_conditions)} 个海况...")

        all_results = []
        total_cases = len(self._schemes) * len(self._wave_conditions)
        completed = 0

        for scheme in self._schemes:
            print(f"\n正在仿真方案: {scheme.name}")
            for wave_height, wave_period in self._wave_conditions:
                wave_params = self._create_wave_params(wave_height, wave_period)
                start_time = datetime.now()

                result = self._simulate_single_case(scheme, wave_params)

                elapsed = (datetime.now() - start_time).total_seconds()
                completed += 1

                if result is not None:
                    comparison_result = ComparisonResult(
                        scheme_name=scheme.name,
                        wave_height=wave_height,
                        wave_period=wave_period,
                        max_excitation_force=float(np.max(np.abs(result.hydro_load.excitation_force))),
                        max_radiation_force=float(np.max(np.abs(result.hydro_load.radiation_force))),
                        max_displacement=float(np.max(np.abs(result.structure_response.displacement))),
                        max_stress=float(result.stress_result.max_stress),
                        safety_factor=float(result.stress_result.safety_factor),
                        average_power=float(result.power_result.average_power),
                        peak_power=float(result.power_result.peak_power),
                        annual_energy=float(result.power_result.annual_energy_production),
                        fatigue_life=float(result.fatigue_result.fatigue_life) if result.fatigue_result else 0.0,
                        simulation_time=elapsed
                    )
                    all_results.append(comparison_result)

                    print(f"  [{completed}/{total_cases}] H={wave_height:.1f}m, T={wave_period:.1f}s: "
                          f"功率={comparison_result.average_power/1e3:.2f}kW, "
                          f"应力={comparison_result.max_stress/1e6:.1f}MPa")
                else:
                    print(f"  [{completed}/{total_cases}] H={wave_height:.1f}m, T={wave_period:.1f}s: 仿真失败")

        best_scheme = self._find_best_scheme(all_results)
        summary = self._generate_summary(all_results)

        report = SchemeComparisonReport(
            comparison_id=int(datetime.now().timestamp()),
            schemes=[s.name for s in self._schemes],
            wave_conditions=self._wave_conditions,
            results=all_results,
            best_scheme=best_scheme,
            summary=summary
        )

        return report

    def _find_best_scheme(self, results: List[ComparisonResult]) -> str:
        if not results:
            return ""

        scheme_scores = {}
        for result in results:
            if result.scheme_name not in scheme_scores:
                scheme_scores[result.scheme_name] = 0.0

            score = 0.0
            if result.average_power > 0:
                score += np.log10(result.average_power) * 0.4
            if result.safety_factor > 0:
                score += min(result.safety_factor, 3.0) * 0.3
            if result.fatigue_life > 0:
                score += min(result.fatigue_life, 50.0) * 0.3

            scheme_scores[result.scheme_name] += score

        if scheme_scores:
            return max(scheme_scores, key=scheme_scores.get)
        return ""

    def _generate_summary(self, results: List[ComparisonResult]) -> Dict:
        summary = {
            "total_cases": len(results),
            "scheme_metrics": {}
        }

        for scheme_name in set(r.scheme_name for r in results):
            scheme_results = [r for r in results if r.scheme_name == scheme_name]
            avg_power = np.mean([r.average_power for r in scheme_results])
            avg_stress = np.mean([r.max_stress for r in scheme_results])
            avg_safety = np.mean([r.safety_factor for r in scheme_results])
            avg_fatigue = np.mean([r.fatigue_life for r in scheme_results])

            summary["scheme_metrics"][scheme_name] = {
                "average_power_kw": float(avg_power / 1e3),
                "average_stress_mpa": float(avg_stress / 1e6),
                "average_safety_factor": float(avg_safety),
                "average_fatigue_life_years": float(avg_fatigue),
                "cases_completed": len(scheme_results)
            }

        return summary

    def save_report(self, report: SchemeComparisonReport, output_dir: Optional[str] = None) -> str:
        if output_dir is None:
            output_dir = self.report_params.output_dir

        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"scheme_comparison_{timestamp}.html"
        filepath = os.path.join(output_dir, filename)

        html = self._generate_html_report(report)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html)

        report.report_path = filepath
        return filepath

    def _generate_html_report(self, report: SchemeComparisonReport) -> str:
        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>结构方案对比报告</title>
    <style>
        body {{ font-family: "Microsoft YaHei", Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1400px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; }}
        h1 {{ color: #1a5276; border-bottom: 3px solid #2980b9; padding-bottom: 10px; }}
        h2 {{ color: #2c3e50; margin-top: 30px; border-left: 4px solid #3498db; padding-left: 10px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
        th, td {{ padding: 12px; text-align: center; border: 1px solid #ddd; }}
        th {{ background-color: #3498db; color: white; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        .best {{ background-color: #d4edda !important; font-weight: bold; }}
        .data-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 15px; margin: 15px 0; }}
        .data-card {{ background: #f8f9fa; padding: 20px; border-radius: 8px; border-top: 3px solid #3498db; }}
        .data-card h4 {{ margin: 0 0 10px 0; color: #2c3e50; }}
        .data-card .value {{ font-size: 24px; font-weight: bold; color: #2980b9; }}
        .scheme-box {{ border: 1px solid #ddd; padding: 15px; border-radius: 8px; margin-bottom: 10px; }}
        .tag {{ display: inline-block; background: #3498db; color: white; padding: 3px 8px; border-radius: 4px; font-size: 12px; margin-right: 5px; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🏗️ 结构方案对比报告</h1>
        <p><strong>报告生成时间：</strong>{datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}</p>
        <p><strong>推荐方案：</strong><span style="color: #27ae60; font-weight: bold;">{report.best_scheme}</span></p>

        <h2>一、对比方案概述</h2>
"""

        for scheme in self._schemes:
            tags_html = " ".join(f'<span class="tag">{tag}</span>' for tag in scheme.tags)
            html += f"""
        <div class="scheme-box">
            <h3>{scheme.name}</h3>
            <p>{scheme.description}</p>
            {tags_html}
            <p><small>浮体半径: {scheme.structure_params.buoy_radius}m | 吃水: {scheme.structure_params.draft}m | 质量: {scheme.structure_params.mass/1e3:.0f}t</small></p>
        </div>
"""

        html += """
        <h2>二、方案对比汇总</h2>
        <table>
            <tr>
                <th>方案名称</th>
                <th>平均功率 (kW)</th>
                <th>平均应力 (MPa)</th>
                <th>平均安全系数</th>
                <th>平均疲劳寿命 (年)</th>
                <th>完成案例数</th>
            </tr>
"""

        for scheme_name, metrics in report.summary["scheme_metrics"].items():
            is_best = (scheme_name == report.best_scheme)
            best_class = "best" if is_best else ""
            html += f"""
            <tr class="{best_class}">
                <td>{scheme_name}{' 🏆' if is_best else ''}</td>
                <td>{metrics['average_power_kw']:.2f}</td>
                <td>{metrics['average_stress_mpa']:.1f}</td>
                <td>{metrics['average_safety_factor']:.2f}</td>
                <td>{metrics['average_fatigue_life_years']:.1f}</td>
                <td>{metrics['cases_completed']}</td>
            </tr>
"""

        html += """
        </table>

        <h2>三、详细对比数据</h2>
        <table>
            <tr>
                <th>方案</th>
                <th>波高 (m)</th>
                <th>周期 (s)</th>
                <th>最大激励力 (kN)</th>
                <th>最大辐射力 (kN)</th>
                <th>最大位移 (m)</th>
                <th>最大应力 (MPa)</th>
                <th>安全系数</th>
                <th>平均功率 (kW)</th>
                <th>年发电量 (kWh)</th>
                <th>疲劳寿命 (年)</th>
            </tr>
"""

        for result in report.results:
            html += f"""
            <tr>
                <td>{result.scheme_name}</td>
                <td>{result.wave_height:.1f}</td>
                <td>{result.wave_period:.1f}</td>
                <td>{result.max_excitation_force/1e3:.1f}</td>
                <td>{result.max_radiation_force/1e3:.1f}</td>
                <td>{result.max_displacement:.2f}</td>
                <td>{result.max_stress/1e6:.1f}</td>
                <td>{result.safety_factor:.2f}</td>
                <td>{result.average_power/1e3:.2f}</td>
                <td>{result.annual_energy:.0f}</td>
                <td>{result.fatigue_life:.1f}</td>
            </tr>
"""

        html += """
        </table>

        <h2>四、方案推荐说明</h2>
        <div style="background: #d4edda; padding: 20px; border-radius: 8px; border-left: 4px solid #28a745;">
            <p><strong>推荐方案：</strong>{report.best_scheme}</p>
            <p>推荐依据：综合考虑发电功率（40%权重）、结构安全系数（30%权重）和疲劳寿命（30%权重）进行多目标优化评分。</p>
        </div>

        <hr>
        <p style="text-align: center; color: #7f8c8d;">
            <em>本报告由波浪能发电仿真系统自动生成</em>
        </p>
    </div>
</body>
</html>"""

        return html


def create_comparator(
    scheduling_params: SchedulingParameters,
    report_params: ReportParameters,
    base_power_params: PowerSystemParameters
) -> StructureSchemeComparator:
    return StructureSchemeComparator(scheduling_params, report_params, base_power_params)
