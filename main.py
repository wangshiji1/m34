"""
波浪能发电仿真系统 - 主程序入口

支持命令行参数配置，执行单海况或批量海况仿真。
"""

import argparse
import sys
import os
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import (
    load_config,
    WaveFieldModel,
    HydroLoadCalculator,
    StructureStressAnalyzer,
    PowerOutputPredictor,
    FatigueAnalyzer,
    BatchSimulationManager,
    OceanEngineeringReportGenerator,
    WaveParameters,
    WaveSpectrumType,
    ReportFormat,
    StructureParameters,
    PowerSystemParameters,
    StructureSchemeComparator,
    ParameterSensitivityAnalyzer,
    ConfigurationTemplateManager,
    TemplateType,
    DeviceType
)


def run_single_simulation(config_path=None, output_format=None):
    print("=" * 70)
    print("🌊 波浪能发电装置仿真系统")
    print("=" * 70)

    start_time = time.time()

    loader = load_config(config_path)
    wave_params = loader.get_wave_parameters()
    structure_params = loader.get_structure_parameters()
    power_params = loader.get_power_system_parameters()
    report_params = loader.get_report_parameters()

    if output_format:
        report_params.output_format = ReportFormat(output_format)

    print("\n[1/6] 波浪场建模...")
    wave_model = WaveFieldModel(wave_params)
    wave_field = wave_model.run()
    print(f"  ✓ 波浪场建模完成，波浪能量: {wave_field.wave_energy/1e3:.2f} kJ/m²")

    print("[2/6] 水动力载荷计算...")
    hydro_calculator = HydroLoadCalculator(wave_params, structure_params)
    hydro_load = hydro_calculator.run(wave_field)
    print(f"  ✓ 水动力载荷计算完成，最大激励力: {np.max(np.abs(hydro_load.excitation_force))/1e3:.2f} kN")

    print("[3/6] 结构应力仿真...")
    stress_analyzer = StructureStressAnalyzer(structure_params)
    stress_analyzer.wave_params = wave_params
    structure_response = stress_analyzer.solve_structure_response(hydro_load, wave_field)
    stress_result = stress_analyzer.run(structure_response, hydro_load)
    print(f"  ✓ 结构应力仿真完成，最大应力: {stress_result.max_stress/1e6:.2f} MPa，安全系数: {stress_result.safety_factor:.2f}")

    print("[4/6] 功率输出预测...")
    power_predictor = PowerOutputPredictor(wave_params, structure_params, power_params)
    power_result = power_predictor.run(structure_response)
    print(f"  ✓ 功率输出预测完成，平均功率: {power_result.average_power/1e3:.2f} kW")

    print("[5/6] 疲劳寿命分析...")
    fatigue_analyzer = FatigueAnalyzer(structure_params)
    fatigue_result = fatigue_analyzer.run(stress_result)
    print(f"  ✓ 疲劳寿命分析完成，预计疲劳寿命: {fatigue_result.fatigue_life:.1f} 年")

    print("[6/6] 生成仿真报告...")
    from src import SimulationResult
    result = SimulationResult(
        wave_params=wave_params,
        structure_params=structure_params,
        wave_field=wave_field,
        hydro_load=hydro_load,
        structure_response=structure_response,
        stress_result=stress_result,
        power_result=power_result,
        fatigue_result=fatigue_result
    )

    report_generator = OceanEngineeringReportGenerator(report_params)
    report_path = report_generator.generate_single_report(result)
    print(f"  ✓ 仿真报告已生成: {report_path}")

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"✅ 仿真完成！总耗时: {elapsed:.2f} 秒")
    print("=" * 70)

    return result


def run_batch_simulation(config_path=None, output_format=None,
                         wave_height_range=None, period_range=None):
    print("=" * 70)
    print("🌊 波浪能发电装置批量仿真系统")
    print("=" * 70)

    start_time = time.time()

    loader = load_config(config_path)
    wave_params = loader.get_wave_parameters()
    structure_params = loader.get_structure_parameters()
    power_params = loader.get_power_system_parameters()
    scheduling_params = loader.get_scheduling_parameters()
    report_params = loader.get_report_parameters()

    if output_format:
        report_params.output_format = ReportFormat(output_format)

    if wave_height_range is None:
        wave_height_range = (1.0, 4.0)
    if period_range is None:
        period_range = (5.0, 12.0)

    print(f"\n海况范围: 波高 {wave_height_range[0]}-{wave_height_range[1]}m, "
          f"周期 {period_range[0]}-{period_range[1]}s")

    manager = BatchSimulationManager(
        structure_params, power_params, scheduling_params, report_params
    )

    sea_states = manager.generate_sea_states(
        wave_height_range, period_range, num_heights=5, num_periods=5
    )
    print(f"生成 {len(sea_states)} 个海况仿真任务")

    print("\n执行批量仿真...")
    batch_result = manager.run_simulation(sea_states)

    print(f"\n批量仿真完成:")
    print(f"  完成任务数: {len(batch_result.tasks)}")
    print(f"  平均功率: {batch_result.average_power/1e3:.2f} kW")
    print(f"  预计年发电量: {batch_result.annual_energy:.0f} kWh")

    print("\n生成批量仿真报告...")
    report_generator = OceanEngineeringReportGenerator(report_params)
    report_path = report_generator.generate_batch_report(batch_result)
    print(f"  ✓ 批量仿真报告已生成: {report_path}")

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"✅ 批量仿真完成！总耗时: {elapsed:.2f} 秒")
    print("=" * 70)

    return batch_result


def run_scheme_comparison(config_path=None, output_format=None):
    print("=" * 70)
    print("🏗️ 结构方案对比仿真")
    print("=" * 70)

    loader = load_config(config_path)
    structure_params = loader.get_structure_parameters()
    power_params = loader.get_power_system_parameters()
    scheduling_params = loader.get_scheduling_parameters()
    report_params = loader.get_report_parameters()

    if output_format:
        report_params.output_format = ReportFormat(output_format)

    comparator = StructureSchemeComparator(
        scheduling_params, report_params, power_params
    )

    comparator.add_scheme(
        name="方案A-标准型",
        description="标准点吸收式波浪能装置，适用于常规海况",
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
        tags=["标准", "点吸收式"]
    )

    comparator.add_scheme(
        name="方案B-大型化",
        description="增大浮体半径，提高波浪能捕获效率",
        structure_params=StructureParameters(
            device_type=DeviceType.POINT_ABSORBER,
            buoy_radius=7.0,
            draft=4.0,
            mass=80000.0,
            damping_coefficient=3000.0,
            stiffness_coefficient=2000.0,
            pto_damping=2000.0,
            yield_strength=2.5e8,
            elastic_modulus=2.1e11,
            fatigue_strength_coefficient=1.5e8,
            sn_curve_slope=4.0,
            moment_of_inertia=0.08
        ),
        tags=["大型", "高效率"]
    )

    comparator.add_scheme(
        name="方案C-紧凑型",
        description="紧凑设计，适用于安装空间受限的场合",
        structure_params=StructureParameters(
            device_type=DeviceType.POINT_ABSORBER,
            buoy_radius=3.5,
            draft=2.5,
            mass=30000.0,
            damping_coefficient=1500.0,
            stiffness_coefficient=1200.0,
            pto_damping=1000.0,
            yield_strength=3.0e8,
            elastic_modulus=2.1e11,
            fatigue_strength_coefficient=1.8e8,
            sn_curve_slope=4.0,
            moment_of_inertia=0.03
        ),
        tags=["紧凑", "轻量化"]
    )

    wave_conditions = [
        (1.5, 6.0),
        (2.0, 7.0),
        (2.5, 8.0),
        (3.0, 9.0),
        (3.5, 10.0)
    ]

    comparator.set_wave_conditions(wave_conditions)

    print(f"\n已添加 {len(comparator._schemes)} 个对比方案，{len(wave_conditions)} 个海况")
    print("开始仿真对比...\n")

    report = comparator.run_comparison()

    print(f"\n{'=' * 70}")
    print(f"🏆 推荐方案: {report.best_scheme}")
    print(f"{'=' * 70}")

    report_path = comparator.save_report(report)
    print(f"\n✓ 方案对比报告已生成: {report_path}")

    return report


def run_sensitivity_analysis(config_path=None, output_format=None, target_output="average_power"):
    print("=" * 70)
    print("📊 参数敏感度分析")
    print("=" * 70)

    loader = load_config(config_path)
    wave_params = loader.get_wave_parameters()
    structure_params = loader.get_structure_parameters()
    power_params = loader.get_power_system_parameters()
    report_params = loader.get_report_parameters()

    if output_format:
        report_params.output_format = ReportFormat(output_format)

    analyzer = ParameterSensitivityAnalyzer(
        wave_params, structure_params, power_params, report_params
    )

    analyzer.add_parameter(
        name="significant_wave_height",
        display_name="有效波高",
        base_value=wave_params.significant_wave_height,
        lower_bound=1.0,
        upper_bound=5.0,
        unit="m",
        category="wave"
    )

    analyzer.add_parameter(
        name="peak_period",
        display_name="谱峰周期",
        base_value=wave_params.peak_period,
        lower_bound=4.0,
        upper_bound=15.0,
        unit="s",
        category="wave"
    )

    analyzer.add_parameter(
        name="buoy_radius",
        display_name="浮体半径",
        base_value=structure_params.buoy_radius,
        lower_bound=3.0,
        upper_bound=8.0,
        unit="m",
        category="structure"
    )

    analyzer.add_parameter(
        name="pto_damping",
        display_name="PTO阻尼系数",
        base_value=structure_params.pto_damping,
        lower_bound=500.0,
        upper_bound=3000.0,
        unit="N·s/m",
        category="structure"
    )

    analyzer.add_parameter(
        name="damping_coefficient",
        display_name="阻尼系数",
        base_value=structure_params.damping_coefficient,
        lower_bound=1000.0,
        upper_bound=5000.0,
        unit="N·s/m",
        category="structure"
    )

    analyzer.add_parameter(
        name="pto_efficiency",
        display_name="PTO效率",
        base_value=power_params.pto_efficiency,
        lower_bound=0.7,
        upper_bound=0.95,
        unit="",
        category="power"
    )

    analyzer.set_analysis_settings(trajectory_size=8, num_levels=4)

    print(f"目标输出: {target_output}")
    print(f"分析参数: {len(analyzer._parameters)} 个")
    print("开始分析...\n")

    report = analyzer.run_analysis(target_output=target_output, num_trajectories=8)

    print(f"\n{'=' * 70}")
    print(f"最敏感参数: {report.results[0].display_name if report.results else 'N/A'}")
    print(f"总仿真次数: {report.total_simulations}")
    print(f"分析耗时: {report.analysis_time:.1f} 秒")
    print(f"{'=' * 70}")

    report_path = analyzer.save_report(report)
    print(f"\n✓ 敏感度分析报告已生成: {report_path}")

    return report


def manage_templates(command: str = "list", template_type: str = "all", **kwargs):
    manager = ConfigurationTemplateManager()

    if command == "init":
        print("初始化模板库...")
        manager.create_default_templates()
        print("✓ 默认模板已创建")
        return

    elif command == "list":
        ttype = None
        if template_type == "wave":
            ttype = TemplateType.WAVE
        elif template_type == "structure":
            ttype = TemplateType.STRUCTURE
        elif template_type == "power":
            ttype = TemplateType.POWER
        elif template_type == "full":
            ttype = TemplateType.FULL

        templates = manager.list_templates(template_type=ttype)
        print(f"\n模板列表 (共 {len(templates)} 个):\n")
        manager.print_template_list(templates)
        return

    elif command == "delete":
        template_id = kwargs.get("template_id")
        if template_id:
            if manager.delete_template(template_id):
                print(f"✓ 模板 {template_id} 已删除")
            else:
                print(f"✗ 模板 {template_id} 不存在")
        return

    elif command == "save":
        loader = load_config(kwargs.get("config_path"))
        name = kwargs.get("name", "自定义模板")
        description = kwargs.get("description", "")
        ttype = kwargs.get("type", "full")

        if ttype == "wave":
            wave_params = loader.get_wave_parameters()
            template = manager.save_wave_template(
                name=name,
                params=wave_params,
                description=description
            )
            print(f"✓ 海况模板已保存: {template.template_id}")
        elif ttype == "structure":
            structure_params = loader.get_structure_parameters()
            template = manager.save_structure_template(
                name=name,
                params=structure_params,
                description=description
            )
            print(f"✓ 结构模板已保存: {template.template_id}")
        elif ttype == "full":
            wave_params = loader.get_wave_parameters()
            structure_params = loader.get_structure_parameters()
            power_params = loader.get_power_system_parameters()
            template = manager.save_full_template(
                name=name,
                wave_params=wave_params,
                structure_params=structure_params,
                power_params=power_params,
                description=description
            )
            print(f"✓ 完整模板已保存: {template.template_id}")
        return

    elif command == "load":
        template_id = kwargs.get("template_id")
        ttype = kwargs.get("type", "full")

        if ttype == "wave":
            params = manager.load_wave_template(template_id)
            if params:
                print(f"✓ 海况模板加载成功: {template_id}")
                print(f"  有效波高: {params.significant_wave_height}m")
                print(f"  谱峰周期: {params.peak_period}s")
        elif ttype == "structure":
            params = manager.load_structure_template(template_id)
            if params:
                print(f"✓ 结构模板加载成功: {template_id}")
                print(f"  浮体半径: {params.buoy_radius}m")
                print(f"  吃水深度: {params.draft}m")
        elif ttype == "full":
            params = manager.load_full_template(template_id)
            if params:
                print(f"✓ 完整模板加载成功: {template_id}")
        return

    else:
        print(f"未知命令: {command}")
        print("可用命令: init, list, save, load, delete")


def main():
    parser = argparse.ArgumentParser(
        description="波浪能发电装置仿真系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单海况仿真
  python main.py
  python main.py --config my_config.yaml
  python main.py --format html

  # 批量海况仿真
  python main.py --batch
  python main.py --batch --hmin 1.0 --hmax 4.0 --tmin 5.0 --tmax 12.0

  # 结构方案对比
  python main.py --compare
  python main.py --compare --format html

  # 参数敏感度分析
  python main.py --sensitivity
  python main.py --sensitivity --target average_power
  python main.py --sensitivity --target max_stress

  # 模板管理
  python main.py --template init
  python main.py --template list
  python main.py --template list --template-type wave
  python main.py --template save --name "自定义海况" --type wave
  python main.py --template load --id <template_id> --type wave
  python main.py --template delete --id <template_id>
        """
    )

    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="配置文件路径 (默认: config.yaml)"
    )

    parser.add_argument(
        "--batch", "-b",
        action="store_true",
        help="运行批量海况仿真"
    )

    parser.add_argument(
        "--compare",
        action="store_true",
        help="运行结构方案对比仿真"
    )

    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="运行参数敏感度分析"
    )

    parser.add_argument(
        "--target",
        type=str,
        default="average_power",
        choices=["average_power", "peak_power", "max_stress", "safety_factor",
                "max_displacement", "max_hydro_force", "annual_energy"],
        help="敏感度分析目标输出 (默认: average_power)"
    )

    parser.add_argument(
        "--template",
        type=str,
        choices=["init", "list", "save", "load", "delete"],
        help="模板管理命令: init, list, save, load, delete"
    )

    parser.add_argument(
        "--template-type",
        type=str,
        default="all",
        choices=["all", "wave", "structure", "power", "full"],
        help="模板类型 (默认: all)"
    )

    parser.add_argument(
        "--name",
        type=str,
        help="模板名称 (用于save命令)"
    )

    parser.add_argument(
        "--description",
        type=str,
        default="",
        help="模板描述 (用于save命令)"
    )

    parser.add_argument(
        "--id",
        type=str,
        help="模板ID (用于load/delete命令)"
    )

    parser.add_argument(
        "--format", "-f",
        type=str,
        choices=["html", "txt", "pdf"],
        default=None,
        help="报告输出格式 (默认: html)"
    )

    parser.add_argument(
        "--hmin",
        type=float,
        default=None,
        help="批量仿真最小波高 (m)"
    )

    parser.add_argument(
        "--hmax",
        type=float,
        default=None,
        help="批量仿真最大波高 (m)"
    )

    parser.add_argument(
        "--tmin",
        type=float,
        default=None,
        help="批量仿真最小周期 (s)"
    )

    parser.add_argument(
        "--tmax",
        type=float,
        default=None,
        help="批量仿真最大周期 (s)"
    )

    args = parser.parse_args()

    try:
        if args.template:
            manage_templates(
                command=args.template,
                template_type=args.template_type,
                template_id=args.id,
                name=args.name,
                description=args.description,
                config_path=args.config,
                type=args.template_type
            )
        elif args.compare:
            run_scheme_comparison(
                config_path=args.config,
                output_format=args.format
            )
        elif args.sensitivity:
            run_sensitivity_analysis(
                config_path=args.config,
                output_format=args.format,
                target_output=args.target
            )
        elif args.batch:
            wave_height_range = None
            period_range = None

            if args.hmin is not None and args.hmax is not None:
                wave_height_range = (args.hmin, args.hmax)
            if args.tmin is not None and args.tmax is not None:
                period_range = (args.tmin, args.tmax)

            run_batch_simulation(
                config_path=args.config,
                output_format=args.format,
                wave_height_range=wave_height_range,
                period_range=period_range
            )
        else:
            run_single_simulation(
                config_path=args.config,
                output_format=args.format
            )
    except Exception as e:
        print(f"\n❌ 仿真出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
