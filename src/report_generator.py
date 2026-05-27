"""
波浪能发电仿真系统 - 海洋工程仿真报告生成器

生成专业的海洋工程仿真报告，包含：
- 仿真概述和参数说明
- 波浪场分析结果
- 水动力载荷分析
- 结构应力分析
- 功率输出预测
- 疲劳寿命评估
- 结论与建议
"""

import os
import json
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
from .models import (
    SimulationResult,
    BatchSimulationResult,
    WaveParameters,
    StructureParameters,
    PowerSystemParameters,
    ReportParameters
)


class OceanEngineeringReportGenerator:
    """
    海洋工程仿真报告生成器

    生成符合海洋工程标准的专业仿真报告。
    """

    def __init__(self, report_params: ReportParameters):
        self.report_params = report_params

    def generate_single_report(
        self,
        result: SimulationResult,
        output_dir: Optional[str] = None
    ) -> str:
        if output_dir is None:
            output_dir = self.report_params.output_dir

        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"simulation_report_{timestamp}.{self.report_params.output_format.value}"
        filepath = os.path.join(output_dir, filename)

        if self.report_params.output_format.value == "html":
            content = self._generate_html_report(result)
        elif self.report_params.output_format.value == "txt":
            content = self._generate_txt_report(result)
        else:
            content = self._generate_txt_report(result)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)

        return filepath

    def generate_batch_report(
        self,
        batch_result: BatchSimulationResult,
        output_dir: Optional[str] = None
    ) -> str:
        if output_dir is None:
            output_dir = self.report_params.output_dir

        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"batch_simulation_report_{timestamp}.{self.report_params.output_format.value}"
        filepath = os.path.join(output_dir, filename)

        if self.report_params.output_format.value == "html":
            content = self._generate_batch_html_report(batch_result)
        elif self.report_params.output_format.value == "txt":
            content = self._generate_batch_txt_report(batch_result)
        else:
            content = self._generate_batch_txt_report(batch_result)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)

        return filepath

    def _generate_html_report(self, result: SimulationResult) -> str:
        wave_params = result.wave_params
        structure_params = result.structure_params
        wave_field = result.wave_field
        hydro_load = result.hydro_load
        stress_result = result.stress_result
        power_result = result.power_result
        fatigue_result = result.fatigue_result

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>波浪能发电装置仿真报告</title>
    <style>
        body {{
            font-family: "Microsoft YaHei", Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #1a5276;
            border-bottom: 3px solid #2980b9;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #2c3e50;
            margin-top: 30px;
            border-left: 4px solid #3498db;
            padding-left: 10px;
        }}
        h3 {{
            color: #34495e;
            margin-top: 20px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border: 1px solid #ddd;
        }}
        th {{
            background-color: #3498db;
            color: white;
        }}
        tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
        .highlight {{
            background-color: #fff3cd;
            padding: 15px;
            border-radius: 5px;
            border-left: 4px solid #ffc107;
            margin: 15px 0;
        }}
        .success {{
            background-color: #d4edda;
            padding: 15px;
            border-radius: 5px;
            border-left: 4px solid #28a745;
            margin: 15px 0;
        }}
        .warning {{
            background-color: #f8d7da;
            padding: 15px;
            border-radius: 5px;
            border-left: 4px solid #dc3545;
            margin: 15px 0;
        }}
        .info {{
            background-color: #d1ecf1;
            padding: 15px;
            border-radius: 5px;
            border-left: 4px solid #17a2b8;
            margin: 15px 0;
        }}
        .data-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 15px;
            margin: 15px 0;
        }}
        .data-card {{
            background: #f8f9fa;
            padding: 20px;
            border-radius: 8px;
            border-top: 3px solid #3498db;
        }}
        .data-card h4 {{
            margin: 0 0 10px 0;
            color: #2c3e50;
        }}
        .data-card .value {{
            font-size: 24px;
            font-weight: bold;
            color: #2980b9;
        }}
        .data-card .unit {{
            font-size: 14px;
            color: #7f8c8d;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🌊 波浪能发电装置仿真报告</h1>
        <p><strong>报告生成时间：</strong>{datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}</p>

        <h2>一、仿真概述</h2>
        <div class="info">
            <p>本报告基于线性波理论和势流理论，对波浪能发电装置在特定海况下的
            水动力性能、结构响应、功率输出及疲劳寿命进行了全面仿真分析。</p>
        </div>

        <h2>二、输入参数</h2>
        <h3>2.1 海浪参数</h3>
        <table>
            <tr><th>参数</th><th>数值</th><th>单位</th></tr>
            <tr><td>波浪谱类型</td><td>{wave_params.spectrum_type.value}</td><td>-</td></tr>
            <tr><td>有效波高</td><td>{wave_params.significant_wave_height:.2f}</td><td>m</td></tr>
            <tr><td>谱峰周期</td><td>{wave_params.peak_period:.2f}</td><td>s</td></tr>
            <tr><td>峰值增强因子</td><td>{wave_params.gamma:.1f}</td><td>-</td></tr>
            <tr><td>波浪方向</td><td>{wave_params.wave_direction:.1f}</td><td>°</td></tr>
            <tr><td>水深</td><td>{wave_params.water_depth:.1f}</td><td>m</td></tr>
            <tr><td>仿真时长</td><td>{wave_params.simulation_duration:.0f}</td><td>s</td></tr>
        </table>

        <h3>2.2 装置结构参数</h3>
        <table>
            <tr><th>参数</th><th>数值</th><th>单位</th></tr>
            <tr><td>装置类型</td><td>{structure_params.device_type.value}</td><td>-</td></tr>
            <tr><td>浮体半径</td><td>{structure_params.buoy_radius:.2f}</td><td>m</td></tr>
            <tr><td>吃水深度</td><td>{structure_params.draft:.2f}</td><td>m</td></tr>
            <tr><td>浮体质量</td><td>{structure_params.mass:.0f}</td><td>kg</td></tr>
            <tr><td>阻尼系数</td><td>{structure_params.damping_coefficient:.1f}</td><td>N·s/m</td></tr>
            <tr><td>刚度系数</td><td>{structure_params.stiffness_coefficient:.1f}</td><td>N/m</td></tr>
            <tr><td>屈服强度</td><td>{structure_params.yield_strength/1e6:.1f}</td><td>MPa</td></tr>
        </table>

        <h2>三、波浪场分析</h2>
        <div class="data-grid">
            <div class="data-card">
                <h4>波浪能量</h4>
                <span class="value">{wave_field.wave_energy/1e3:.2f}</span>
                <span class="unit">kJ/m²</span>
            </div>
            <div class="data-card">
                <h4>最大波面升高</h4>
                <span class="value">{np.max(np.abs(wave_field.wave_elevation)):.2f}</span>
                <span class="unit">m</span>
            </div>
            <div class="data-card">
                <h4>最大水质点速度</h4>
                <span class="value">{np.max(np.abs(wave_field.wave_velocity)):.2f}</span>
                <span class="unit">m/s</span>
            </div>
        </div>

        <h2>四、水动力载荷分析</h2>
        <div class="data-grid">
            <div class="data-card">
                <h4>最大激励力</h4>
                <span class="value">{np.max(np.abs(hydro_load.excitation_force))/1e3:.2f}</span>
                <span class="unit">kN</span>
            </div>
            <div class="data-card">
                <h4>最大辐射力</h4>
                <span class="value">{np.max(np.abs(hydro_load.radiation_force))/1e3:.2f}</span>
                <span class="unit">kN</span>
            </div>
            <div class="data-card">
                <h4>附加质量</h4>
                <span class="value">{hydro_load.added_mass/1e3:.2f}</span>
                <span class="unit">t</span>
            </div>
        </div>

        <h2>五、结构应力分析</h2>
        <div class="data-grid">
            <div class="data-card">
                <h4>最大Von Mises应力</h4>
                <span class="value">{stress_result.max_stress/1e6:.2f}</span>
                <span class="unit">MPa</span>
            </div>
            <div class="data-card">
                <h4>应力集中系数</h4>
                <span class="value">{stress_result.stress_concentration_factor:.2f}</span>
                <span class="unit">-</span>
            </div>
            <div class="data-card">
                <h4>安全系数</h4>
                <span class="value">{stress_result.safety_factor:.2f}</span>
                <span class="unit">-</span>
            </div>
        </div>

        {"<div class='success'><p>✅ 结构安全系数大于1.5，结构强度满足要求。</p></div>" if stress_result.safety_factor >= 1.5 else "<div class='warning'><p>⚠️ 结构安全系数低于1.5，建议进行结构优化或降低设计海况。</p></div>"}

        <h2>六、功率输出预测</h2>
        <div class="data-grid">
            <div class="data-card">
                <h4>平均功率</h4>
                <span class="value">{power_result.average_power/1e3:.2f}</span>
                <span class="unit">kW</span>
            </div>
            <div class="data-card">
                <h4>峰值功率</h4>
                <span class="value">{power_result.peak_power/1e3:.2f}</span>
                <span class="unit">kW</span>
            </div>
            <div class="data-card">
                <h4>容量因子</h4>
                <span class="value">{power_result.capacity_factor*100:.1f}</span>
                <span class="unit">%</span>
            </div>
            <div class="data-card">
                <h4>年发电量</h4>
                <span class="value">{power_result.annual_energy_production:.0f}</span>
                <span class="unit">kWh</span>
            </div>
        </div>
"""

        if self.report_params.include_fatigue_analysis and fatigue_result is not None:
            html += f"""
        <h2>七、疲劳寿命评估</h2>
        <div class="data-grid">
            <div class="data-card">
                <h4>疲劳损伤率</h4>
                <span class="value">{fatigue_result.damage_rate:.6f}</span>
                <span class="unit">/s</span>
            </div>
            <div class="data-card">
                <h4>预计疲劳寿命</h4>
                <span class="value">{fatigue_result.fatigue_life:.1f}</span>
                <span class="unit">年</span>
            </div>
            <div class="data-card">
                <h4>累积损伤</h4>
                <span class="value">{fatigue_result.cumulative_damage:.6f}</span>
                <span class="unit">-</span>
            </div>
        </div>

        {"<div class='success'><p>✅ 预计疲劳寿命大于25年，满足设计寿命要求。</p></div>" if fatigue_result.fatigue_life >= 25 else "<div class='warning'><p>⚠️ 预计疲劳寿命低于25年，建议进行结构优化或材料升级。</p></div>"}
"""

        html += f"""
        <h2>八、结论与建议</h2>
        <div class="highlight">
            <h4>主要结论：</h4>
            <ol>
                <li>在有效波高{wave_params.significant_wave_height:.1f}m、谱峰周期{wave_params.peak_period:.1f}s的海况下，
                    装置平均发电功率为{power_result.average_power/1e3:.2f}kW，年发电量约{power_result.annual_energy_production:.0f}kWh。</li>
                <li>结构最大Von Mises应力为{stress_result.max_stress/1e6:.1f}MPa，安全系数为{stress_result.safety_factor:.2f}。</li>
                {"<li>预计疲劳寿命为{fatigue_result.fatigue_life:.1f}年。</li>" if fatigue_result is not None else ""}
            </ol>
            <h4>建议：</h4>
            <ul>
                <li>建议进一步开展非线性时域仿真验证极端海况下的结构响应</li>
                <li>可考虑优化PTO阻尼参数以提高能量捕获效率</li>
                <li>建议进行缩比模型试验验证仿真结果</li>
            </ul>
        </div>

        <hr>
        <p style="text-align: center; color: #7f8c8d;">
            <em>本报告由波浪能发电仿真系统自动生成</em>
        </p>
    </div>
</body>
</html>"""
        return html

    def _generate_txt_report(self, result: SimulationResult) -> str:
        wave_params = result.wave_params
        structure_params = result.structure_params
        wave_field = result.wave_field
        hydro_load = result.hydro_load
        stress_result = result.stress_result
        power_result = result.power_result
        fatigue_result = result.fatigue_result

        txt = f"""
================================================================================
                    波浪能发电装置仿真报告
================================================================================

报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

================================================================================
一、仿真概述
================================================================================

本报告基于线性波理论和势流理论，对波浪能发电装置在特定海况下的
水动力性能、结构响应、功率输出及疲劳寿命进行了全面仿真分析。

================================================================================
二、输入参数
================================================================================

2.1 海浪参数
    波浪谱类型:     {wave_params.spectrum_type.value}
    有效波高:       {wave_params.significant_wave_height:.2f} m
    谱峰周期:       {wave_params.peak_period:.2f} s
    峰值增强因子:   {wave_params.gamma:.1f}
    波浪方向:       {wave_params.wave_direction:.1f} °
    水深:           {wave_params.water_depth:.1f} m
    仿真时长:       {wave_params.simulation_duration:.0f} s

2.2 装置结构参数
    装置类型:       {structure_params.device_type.value}
    浮体半径:       {structure_params.buoy_radius:.2f} m
    吃水深度:       {structure_params.draft:.2f} m
    浮体质量:       {structure_params.mass:.0f} kg
    阻尼系数:       {structure_params.damping_coefficient:.1f} N·s/m
    刚度系数:       {structure_params.stiffness_coefficient:.1f} N/m
    屈服强度:       {structure_params.yield_strength/1e6:.1f} MPa

================================================================================
三、波浪场分析
================================================================================

    波浪能量:               {wave_field.wave_energy/1e3:.2f} kJ/m²
    最大波面升高:           {np.max(np.abs(wave_field.wave_elevation)):.2f} m
    最大水质点速度:         {np.max(np.abs(wave_field.wave_velocity)):.2f} m/s

================================================================================
四、水动力载荷分析
================================================================================

    最大激励力:             {np.max(np.abs(hydro_load.excitation_force))/1e3:.2f} kN
    最大辐射力:             {np.max(np.abs(hydro_load.radiation_force))/1e3:.2f} kN
    附加质量:               {hydro_load.added_mass/1e3:.2f} t

================================================================================
五、结构应力分析
================================================================================

    最大Von Mises应力:      {stress_result.max_stress/1e6:.2f} MPa
    应力集中系数:           {stress_result.stress_concentration_factor:.2f}
    安全系数:               {stress_result.safety_factor:.2f}

    {'[通过] 结构安全系数大于1.5，结构强度满足要求。' if stress_result.safety_factor >= 1.5 else '[警告] 结构安全系数低于1.5，建议进行结构优化或降低设计海况。'}

================================================================================
六、功率输出预测
================================================================================

    平均功率:               {power_result.average_power/1e3:.2f} kW
    峰值功率:               {power_result.peak_power/1e3:.2f} kW
    容量因子:               {power_result.capacity_factor*100:.1f} %
    年发电量:               {power_result.annual_energy_production:.0f} kWh
"""

        if self.report_params.include_fatigue_analysis and fatigue_result is not None:
            txt += f"""
================================================================================
七、疲劳寿命评估
================================================================================

    疲劳损伤率:             {fatigue_result.damage_rate:.6f} /s
    预计疲劳寿命:           {fatigue_result.fatigue_life:.1f} 年
    累积损伤:               {fatigue_result.cumulative_damage:.6f}

    {'[通过] 预计疲劳寿命大于25年，满足设计寿命要求。' if fatigue_result.fatigue_life >= 25 else '[警告] 预计疲劳寿命低于25年，建议进行结构优化或材料升级。'}
"""

        txt += f"""
================================================================================
八、结论与建议
================================================================================

主要结论：
    1. 在有效波高{wave_params.significant_wave_height:.1f}m、谱峰周期{wave_params.peak_period:.1f}s的海况下，
       装置平均发电功率为{power_result.average_power/1e3:.2f}kW，年发电量约{power_result.annual_energy_production:.0f}kWh。
    2. 结构最大Von Mises应力为{stress_result.max_stress/1e6:.1f}MPa，安全系数为{stress_result.safety_factor:.2f}。

建议：
    1. 建议进一步开展非线性时域仿真验证极端海况下的结构响应
    2. 可考虑优化PTO阻尼参数以提高能量捕获效率
    3. 建议进行缩比模型试验验证仿真结果

================================================================================
                    本报告由波浪能发电仿真系统自动生成
================================================================================
"""
        return txt

    def _generate_batch_html_report(self, batch_result: BatchSimulationResult) -> str:
        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>波浪能发电装置批量仿真报告</title>
    <style>
        body {{ font-family: "Microsoft YaHei", Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; }}
        h1 {{ color: #1a5276; border-bottom: 3px solid #2980b9; padding-bottom: 10px; }}
        h2 {{ color: #2c3e50; margin-top: 30px; border-left: 4px solid #3498db; padding-left: 10px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
        th, td {{ padding: 12px; text-align: left; border: 1px solid #ddd; }}
        th {{ background-color: #3498db; color: white; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        .data-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 15px; margin: 15px 0; }}
        .data-card {{ background: #f8f9fa; padding: 20px; border-radius: 8px; border-top: 3px solid #3498db; }}
        .data-card h4 {{ margin: 0 0 10px 0; color: #2c3e50; }}
        .data-card .value {{ font-size: 24px; font-weight: bold; color: #2980b9; }}
        .data-card .unit {{ font-size: 14px; color: #7f8c8d; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🌊 波浪能发电装置批量仿真报告</h1>
        <p><strong>报告生成时间：</strong>{datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}</p>

        <h2>一、批量仿真概述</h2>
        <div class="data-grid">
            <div class="data-card">
                <h4>仿真海况数量</h4>
                <span class="value">{len(batch_result.tasks)}</span>
                <span class="unit">个</span>
            </div>
            <div class="data-card">
                <h4>总仿真时间</h4>
                <span class="value">{batch_result.total_simulation_time:.1f}</span>
                <span class="unit">秒</span>
            </div>
            <div class="data-card">
                <h4>平均发电功率</h4>
                <span class="value">{batch_result.average_power/1e3:.2f}</span>
                <span class="unit">kW</span>
            </div>
            <div class="data-card">
                <h4>预计年发电量</h4>
                <span class="value">{batch_result.annual_energy:.0f}</span>
                <span class="unit">kWh</span>
            </div>
        </div>

        <h2>二、各海况仿真结果</h2>
        <table>
            <tr>
                <th>序号</th>
                <th>有效波高(m)</th>
                <th>谱峰周期(s)</th>
                <th>平均功率(kW)</th>
                <th>峰值功率(kW)</th>
                <th>安全系数</th>
                <th>状态</th>
            </tr>
"""

        for i, task in enumerate(batch_result.tasks):
            if task.result is not None:
                html += f"""
            <tr>
                <td>{i+1}</td>
                <td>{task.wave_params.significant_wave_height:.2f}</td>
                <td>{task.wave_params.peak_period:.2f}</td>
                <td>{task.result.power_result.average_power/1e3:.2f}</td>
                <td>{task.result.power_result.peak_power/1e3:.2f}</td>
                <td>{task.result.stress_result.safety_factor:.2f}</td>
                <td>{task.status}</td>
            </tr>
"""

        html += """
        </table>

        <h2>三、功率矩阵 (kW)</h2>
        <div style="overflow-x: auto;">
            <table>
                <tr><th>H\\T</th>
"""

        periods = sorted(set(
            t.wave_params.peak_period
            for t in batch_result.tasks
            if t.result is not None
        ))

        for period in periods:
            html += f"<th>{period:.1f}s</th>"
        html += "</tr>"

        heights = sorted(set(
            t.wave_params.significant_wave_height
            for t in batch_result.tasks
            if t.result is not None
        ))

        for height in heights:
            html += f"<tr><td><strong>{height:.1f}m</strong></td>"
            for period in periods:
                power = 0
                for task in batch_result.tasks:
                    if (task.result is not None and
                        abs(task.wave_params.significant_wave_height - height) < 0.01 and
                        abs(task.wave_params.peak_period - period) < 0.01):
                        power = task.result.power_result.average_power / 1e3
                        break
                html += f"<td>{power:.2f}</td>"
            html += "</tr>"

        html += """
            </table>
        </div>

        <h2>四、结论与建议</h2>
        <div style="background: #fff3cd; padding: 15px; border-radius: 5px; border-left: 4px solid #ffc107;">
            <p>基于批量仿真结果，建议进一步分析装置在常见海况下的发电性能，
            优化PTO系统参数以提高整体能量捕获效率。</p>
        </div>

        <hr>
        <p style="text-align: center; color: #7f8c8d;">
            <em>本报告由波浪能发电仿真系统自动生成</em>
        </p>
    </div>
</body>
</html>"""
        return html

    def _generate_batch_txt_report(self, batch_result: BatchSimulationResult) -> str:
        txt = f"""
================================================================================
                波浪能发电装置批量仿真报告
================================================================================

报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

================================================================================
一、批量仿真概述
================================================================================

    仿真海况数量:       {len(batch_result.tasks)} 个
    总仿真时间:         {batch_result.total_simulation_time:.1f} 秒
    平均发电功率:       {batch_result.average_power/1e3:.2f} kW
    预计年发电量:       {batch_result.annual_energy:.0f} kWh

================================================================================
二、各海况仿真结果
================================================================================
"""
        for i, task in enumerate(batch_result.tasks):
            if task.result is not None:
                txt += f"""
    海况 {i+1}:
        有效波高: {task.wave_params.significant_wave_height:.2f} m
        谱峰周期: {task.wave_params.peak_period:.2f} s
        平均功率: {task.result.power_result.average_power/1e3:.2f} kW
        峰值功率: {task.result.power_result.peak_power/1e3:.2f} kW
        安全系数: {task.result.stress_result.safety_factor:.2f}
        状态: {task.status}
"""

        txt += """
================================================================================
                本报告由波浪能发电仿真系统自动生成
================================================================================
"""
        return txt


def create_report_generator(report_params: ReportParameters) -> OceanEngineeringReportGenerator:
    return OceanEngineeringReportGenerator(report_params)
