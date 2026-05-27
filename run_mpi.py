"""
波浪能发电仿真系统 - MPI启动脚本

使用mpirun或mpiexec启动分布式并行仿真：
    mpirun -np 4 python run_mpi.py --batch --hmin 1.0 --hmax 4.0 --tmin 5.0 --tmax 12.0
"""

import argparse
import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from mpi4py import MPI
    HAS_MPI = True
except ImportError:
    HAS_MPI = False
    print("警告: mpi4py未安装，将以单进程模式运行")

from src import (
    load_config,
    BatchSimulationManager,
    OceanEngineeringReportGenerator,
    WaveParameters,
    ReportFormat,
    SimulationResult,
    WaveFieldModel,
    HydroLoadCalculator,
    StructureStressAnalyzer,
    PowerOutputPredictor,
    FatigueAnalyzer,
    TaskScheduler
)


def main():
    parser = argparse.ArgumentParser(
        description="波浪能发电装置MPI并行仿真系统"
    )

    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="配置文件路径"
    )

    parser.add_argument(
        "--batch", "-b",
        action="store_true",
        help="运行批量海况仿真"
    )

    parser.add_argument(
        "--format", "-f",
        type=str,
        choices=["html", "txt"],
        default="html",
        help="报告输出格式"
    )

    parser.add_argument(
        "--hmin", type=float, default=1.0,
        help="批量仿真最小波高 (m)"
    )

    parser.add_argument(
        "--hmax", type=float, default=4.0,
        help="批量仿真最大波高 (m)"
    )

    parser.add_argument(
        "--tmin", type=float, default=5.0,
        help="批量仿真最小周期 (s)"
    )

    parser.add_argument(
        "--tmax", type=float, default=12.0,
        help="批量仿真最大周期 (s)"
    )

    args = parser.parse_args()

    if HAS_MPI:
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
    else:
        rank = 0
        size = 1

    is_master = (rank == 0)

    if is_master:
        print("=" * 70)
        print("🌊 波浪能发电装置MPI并行仿真系统")
        print(f"进程数量: {size}")
        print("=" * 70)

    start_time = time.time()

    loader = load_config(args.config)
    structure_params = loader.get_structure_parameters()
    power_params = loader.get_power_system_parameters()
    scheduling_params = loader.get_scheduling_parameters()
    report_params = loader.get_report_parameters()
    report_params.output_format = ReportFormat(args.format)

    if is_master:
        print(f"\n海况范围: 波高 {args.hmin}-{args.hmax}m, "
              f"周期 {args.tmin}-{args.tmax}s")

    manager = BatchSimulationManager(
        structure_params, power_params, scheduling_params, report_params
    )

    wave_height_range = (args.hmin, args.hmax)
    period_range = (args.tmin, args.tmax)

    sea_states = manager.generate_sea_states(
        wave_height_range, period_range, num_heights=5, num_periods=5
    )

    if is_master:
        print(f"生成 {len(sea_states)} 个海况仿真任务")

    if HAS_MPI and size > 1:
        tasks = manager.create_tasks(sea_states)

        scheduler = TaskScheduler(
            scheduling_params, power_params, report_params
        )

        if is_master:
            print("\n开始分布式并行仿真...")

        completed_tasks = scheduler.run_batch(tasks)

        if is_master:
            batch_result = manager._process_results(completed_tasks)

            print(f"\n批量仿真完成:")
            print(f"  完成任务数: {len(batch_result.tasks)}")
            print(f"  平均功率: {batch_result.average_power/1e3:.2f} kW")
            print(f"  预计年发电量: {batch_result.annual_energy:.0f} kWh")

            report_generator = OceanEngineeringReportGenerator(report_params)
            report_path = report_generator.generate_batch_report(batch_result)
            print(f"\n✓ 批量仿真报告已生成: {report_path}")
    else:
        if is_master:
            print("\n单进程模式运行批量仿真...")
            batch_result = manager.run_simulation(sea_states)

            print(f"\n批量仿真完成:")
            print(f"  完成任务数: {len(batch_result.tasks)}")
            print(f"  平均功率: {batch_result.average_power/1e3:.2f} kW")
            print(f"  预计年发电量: {batch_result.annual_energy:.0f} kWh")

            report_generator = OceanEngineeringReportGenerator(report_params)
            report_path = report_generator.generate_batch_report(batch_result)
            print(f"\n✓ 批量仿真报告已生成: {report_path}")

    if is_master:
        elapsed = time.time() - start_time
        print(f"\n{'=' * 70}")
        print(f"✅ 并行仿真完成！总耗时: {elapsed:.2f} 秒")
        print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
