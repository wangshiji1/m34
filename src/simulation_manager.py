"""
波浪能发电仿真系统 - 批量仿真管理器

管理多海况批量仿真任务：
- 生成多海况参数组合
- 管理仿真任务队列
- 汇总仿真结果
"""

import numpy as np
from typing import List, Dict, Optional
from .models import (
    WaveParameters,
    StructureParameters,
    PowerSystemParameters,
    ReportParameters,
    SchedulingParameters,
    SimulationTask,
    SimulationResult,
    BatchSimulationResult
)
from .task_scheduler import TaskScheduler


class BatchSimulationManager:
    """
    批量仿真管理器

    负责生成多海况批量仿真的任务生成、执行和结果汇总。
    """

    def __init__(
        self,
        structure_params: StructureParameters,
        power_params: PowerSystemParameters,
        scheduling_params: SchedulingParameters,
        report_params: ReportParameters
    ):
        self.structure_params = structure_params
        self.power_params = power_params
        self.scheduling_params = scheduling_params
        self.report_params = report_params
        self._tasks: List[SimulationTask] = []
        self._results: List[SimulationTask] = []

    def generate_sea_states(
        self,
        wave_height_range: tuple,
        period_range: tuple,
        num_heights: int = 5,
        num_periods: int = 5,
        base_wave_params: Optional[WaveParameters] = None
    ) -> List[WaveParameters]:
        if base_wave_params is None:
            base_wave_params = WaveParameters()

        heights = np.linspace(wave_height_range[0], wave_height_range[1], num_heights)
        periods = np.linspace(period_range[0], period_range[1], num_periods)

        sea_states = []
        for height in heights:
            for period in periods:
                params = WaveParameters(
                    spectrum_type=base_wave_params.spectrum_type,
                    significant_wave_height=float(height),
                    peak_period=float(period),
                    gamma=base_wave_params.gamma,
                    wave_direction=base_wave_params.wave_direction,
                    directional_spreading=base_wave_params.directional_spreading,
                    water_depth=base_wave_params.water_depth,
                    simulation_duration=base_wave_params.simulation_duration,
                    time_step=base_wave_params.time_step
                )
                sea_states.append(params)

        return sea_states

    def create_tasks(
        self,
        sea_states: List[WaveParameters],
        structure_params: Optional[StructureParameters] = None
    ) -> List[SimulationTask]:
        if structure_params is None:
            structure_params = self.structure_params

        tasks = []
        for i, wave_params in enumerate(sea_states):
            task = SimulationTask(
                task_id=i,
                wave_params=wave_params,
                structure_params=structure_params,
                priority=0,
                status="pending"
            )
            tasks.append(task)

        self._tasks = tasks
        return tasks

    def run_simulation(
        self,
        sea_states: Optional[List[WaveParameters]] = None
    ) -> BatchSimulationResult:
        if sea_states is None:
            wave_height_range = (1.0, 4.0)
            period_range = (5.0, 12.0)
            sea_states = self.generate_sea_states(wave_height_range, period_range)

        tasks = self.create_tasks(sea_states)

        scheduler = TaskScheduler(
            self.scheduling_params,
            self.power_params,
            self.report_params
        )

        completed_tasks = scheduler.run_batch(tasks)

        return self._process_results(completed_tasks)

    def _process_results(
        self,
        completed_tasks: List[SimulationTask]
    ) -> BatchSimulationResult:
        powers = []
        total_time = 0.0

        for task in completed_tasks:
            if task.result is not None and task.status == "completed":
                powers.append(task.result.power_result.average_power)
                total_time += task.result.simulation_time

        avg_power = np.mean(powers) if powers else 0.0

        unique_heights = sorted(set(
            t.wave_params.significant_wave_height for t in completed_tasks
        ))
        unique_periods = sorted(set(
            t.wave_params.peak_period for t in completed_tasks
        ))

        power_matrix = np.zeros((len(unique_heights), len(unique_periods)))

        for task in completed_tasks:
            if task.result is not None and task.status == "completed":
                h_idx = unique_heights.index(task.wave_params.significant_wave_height)
                t_idx = unique_periods.index(task.wave_params.peak_period)
                power_matrix[h_idx, t_idx] = task.result.power_result.average_power

        hours_per_year = 8760
        annual_energy = avg_power * hours_per_year / 1000

        return BatchSimulationResult(
            batch_id=0,
            tasks=completed_tasks,
            total_simulation_time=total_time,
            average_power=avg_power,
            power_matrix=power_matrix,
            annual_energy=annual_energy
        )

    def get_power_matrix(
        self,
        batch_result: BatchSimulationResult
    ) -> Dict:
        return {
            "wave_heights": sorted(set(
                t.wave_params.significant_wave_height
                for t in batch_result.tasks
                if t.result is not None
            )),
            "periods": sorted(set(
                t.wave_params.peak_period
                for t in batch_result.tasks
                if t.result is not None
            )),
            "power_matrix": batch_result.power_matrix
        }


def create_batch_manager(
    structure_params: StructureParameters,
    power_params: PowerSystemParameters,
    scheduling_params: SchedulingParameters,
    report_params: ReportParameters
) -> BatchSimulationManager:
    return BatchSimulationManager(
        structure_params, power_params, scheduling_params, report_params
    )
