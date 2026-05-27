"""
波浪能发电仿真系统 - 功能示例脚本
"""

import sys
import io
import sys
import os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import (
    load_config,
    ParameterSensitivityAnalyzer,
    StructureSchemeComparator,
    ConfigurationTemplateManager,
    WaveParameters,
    StructureParameters,
    PowerSystemParameters,
    WaveSpectrumType,
    DeviceType
)


def example_sensitivity_analysis():
    print("=" * 70)
    print("示例1: 参数敏感度分析")
    print("=" * 70)

    loader = load_config()
    wave_params = loader.get_wave_params()
    structure_params = loader.get_structure_params()
    power_params = loader.get_power_system_parameters()
    report_params = loader.get_report_parameters()

    analyzer = ParameterSensitivityAnalyzer(
        wave_params, structure_params, power_params, report_params
    )

    analyzer.add_parameter(
        name="significant_wave_height",
        display_name="有效波高",
        base_value=2.5,
        lower_bound=1.0,
        upper_bound=5.0,
        unit="m",
        category="wave"
    )

    analyzer.add_parameter(
        name="peak_period",
        display_name="谱峰周期",
        base_value=8.0,
        lower_bound=4.0,
        upper_bound=15.0,
        unit="s",
        category="wave"
    )

    analyzer.add_parameter(
        name="buoy_radius",
        display_name="浮体半径",
        base_value=5.0,
        lower_bound=3.0,
        upper_bound=8.0,
        unit="m",
        category="structure"
    )

    analyzer.add_parameter(
        name="pto_damping",
        display_name="PTO阻尼系数",
        base_value=1500.0,
        lower_bound=500.0,
        upper_bound=3000.0,
        unit="N·s/m",
        category="structure"
    )

    analyzer.set_analysis_settings(trajectory_size=6, num_levels=4)

    print("分析目标: average_power")
    report = analyzer.run_analysis(target_output="average_power", num_trajectories=6)

    print(f"\n最敏感参数: {report.results[0].display_name}")
    print(f"分析耗时: {report.analysis_time:.1f} 秒")

    report_path = analyzer.save_report(report)
    print(f"报告已保存: {report_path}")

    return report


def example_scheme_comparison():
    print("\n" + "=" * 70)
    print("示例2: 结构方案对比")
    print("=" * 70)

    loader = load_config()
    structure_params = loader.get_structure_params()
    power_params = loader.get_power_system_parameters()
    scheduling_params = loader.get_scheduling_parameters()
    report_params = loader.get_report_parameters()

    comparator = StructureSchemeComparator(
        scheduling_params, report_params, power_params
    )

    comparator.add_scheme(
        name="方案A-标准型",
        description="标准点吸收式",
        structure_params=StructureParameters(
            device_type=DeviceType.POINT_ABSORBER,
            buoy_radius=5.0,
            draft=3.0,
            mass=50000.0,
            damping_coefficient=2000.0,
            stiffness_coefficient=1500.0,
            pto_damping=1500.0,
            yield_strength=2.5e8,
            elastic_modulus=2.1e11,
            fatigue_strength_coefficient=1.5e8,
            sn_curve_slope=4.0,
            moment_of_inertia=0.05
        ),
        tags=["标准"]
    )

    comparator.add_scheme(
        name="方案B-大型",
        description="大型浮体",
        structure_params=StructureParameters(
            device_type=DeviceType.POINT_ABSORBER,
            buoy_radius=6.5,
            draft=3.8,
            mass=70000.0,
            damping_coefficient=2500.0,
            stiffness_coefficient=1800.0,
            pto_damping=1800.0,
            yield_strength=2.5e8,
            elastic_modulus=2.1e11,
            fatigue_strength_coefficient=1.5e8,
            sn_curve_slope=4.0,
            moment_of_inertia=0.07
        ),
        tags=["大型"]
    )

    wave_conditions = [
        (2.0, 7.0),
        (2.5, 8.0),
        (3.0, 9.0)
    ]

    base_wave = WaveParameters(
        spectrum_type=WaveSpectrumType.JONSWAP,
        significant_wave_height=2.5,
        peak_period=8.0,
        simulation_duration=60.0,
        time_step=0.5
    )

    comparator.set_wave_conditions(wave_conditions, base_wave_params=base_wave)

    report = comparator.run_comparison()

    print(f"\n推荐方案: {report.best_scheme}")

    report_path = comparator.save_report(report)
    print(f"报告已保存: {report_path}")

    return report


def example_template_management():
    print("\n" + "=" * 70)
    print("示例3: 模板管理")
    print("=" * 70)

    manager = ConfigurationTemplateManager()

    templates = manager.list_templates()
    print(f"现有模板数量: {len(templates)}")
    manager.print_template_list(templates[:3])

    loader = load_config()
    wave_params = loader.get_wave_params()

    template = manager.save_wave_template(
        name="示例_自定义海况",
        params=wave_params,
        description="从示例海况",
        tags=["示例", "测试"]
    )
    print(f"\n已保存模板: {template.template_id}")

    loaded = manager.load_wave_template(template.template_id)
    if loaded:
        print(f"加载成功: Hs={loaded.significant_wave_height}m, Tp={loaded.peak_period}s")


if __name__ == "__main__":
    example_template_management()
    example_scheme_comparison()
    example_sensitivity_analysis()
    print("\n" + "=" * 70)
    print("所有示例运行完成！")
    print("=" * 70)
