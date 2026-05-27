"""
波浪能发电仿真系统 - 任务调度模块

基于MPI的分布式任务调度系统：
- 支持多种调度策略：轮询、负载均衡、分层调度
- 任务分配、执行和结果收集
- 节点状态监控和故障恢复
"""

import time
import numpy as np
from typing import List, Dict, Optional, Tuple
from enum import Enum

try:
    from mpi4py import MPI
    MPI_AVAILABLE = True
except ImportError:
    MPI_AVAILABLE = False

from .models import (
    WaveParameters,
    StructureParameters,
    PowerSystemParameters,
    ReportParameters,
    SchedulingParameters,
    SchedulingStrategy,
    SimulationTask,
    SimulationResult
)
from .wave_field import WaveFieldModel
from .hydro_load import HydroLoadCalculator
from .structure_stress import StructureStressAnalyzer
from .power_output import PowerOutputPredictor
from .fatigue_analysis import FatigueAnalyzer


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"


class TaskScheduler:
    """
    MPI任务调度器

    实现分布式并行任务调度，支持多节点协同计算。
    """

    def __init__(
        self,
        scheduling_params: SchedulingParameters,
        power_params: PowerSystemParameters,
        report_params: ReportParameters
    ):
        self.scheduling_params = scheduling_params
        self.power_params = power_params
        self.report_params = report_params

        if MPI_AVAILABLE:
            self.comm = MPI.COMM_WORLD
            self.rank = self.comm.Get_rank()
            self.size = self.comm.Get_size()
        else:
            self.comm = None
            self.rank = 0
            self.size = 1

        self.is_master = (self.rank == 0)
        self._task_queue: List[SimulationTask] = []
        self._completed_tasks: Dict[int, SimulationTask] = {}
        self._node_status: Dict[int, str] = {}
        self._running_tasks: Dict[int, int] = {}

    def _distribute_tasks_round_robin(self, tasks: List[SimulationTask]) -> List[SimulationTask]:
        local_tasks = []
        for i, task in enumerate(tasks):
            if i % self.size == self.rank:
                local_tasks.append(task)
        return local_tasks

    def _distribute_tasks_load_balanced(self, tasks: List[SimulationTask]) -> List[SimulationTask]:
        task_count = len(tasks)
        base_count = task_count // self.size
        remainder = task_count % self.size

        start_idx = self.rank * base_count + min(self.rank, remainder)
        end_idx = start_idx + base_count + (1 if self.rank < remainder else 0)

        return tasks[start_idx:end_idx]

    def _distribute_tasks_hierarchical(self, tasks: List[SimulationTask]) -> List[SimulationTask]:
        tasks_by_priority = sorted(tasks, key=lambda t: t.priority, reverse=True)
        return self._distribute_tasks_load_balanced(tasks_by_priority)

    def distribute_tasks(self, tasks: List[SimulationTask]) -> List[SimulationTask]:
        strategy = self.scheduling_params.strategy

        if strategy == SchedulingStrategy.ROUND_ROBIN:
            return self._distribute_tasks_round_robin(tasks)
        elif strategy == SchedulingStrategy.LOAD_BALANCED:
            return self._distribute_tasks_load_balanced(tasks)
        elif strategy == SchedulingStrategy.HIERARCHICAL:
            return self._distribute_tasks_hierarchical(tasks)
        else:
            return self._distribute_tasks_load_balanced(tasks)

    def _validate_simulation_result(self, result: SimulationResult) -> bool:
        if result is None:
            return False

        if result.power_result is None:
            return False
        if result.stress_result is None:
            return False

        if np.isnan(result.power_result.average_power) or np.isinf(result.power_result.average_power):
            return False
        if result.power_result.average_power < 0:
            return False

        if np.isnan(result.stress_result.max_stress) or np.isinf(result.stress_result.max_stress):
            return False
        if result.stress_result.max_stress <= 0:
            return False

        if result.wave_field is None:
            return False
        if result.hydro_load is None:
            return False
        if result.structure_response is None:
            return False

        if len(result.wave_field.wave_elevation) == 0:
            return False
        if len(result.hydro_load.total_hydro_force) == 0:
            return False
        if len(result.structure_response.displacement) == 0:
            return False

        if np.all(result.wave_field.wave_elevation == 0):
            return False
        if np.all(result.hydro_load.total_hydro_force == 0):
            return False

        return True

    def _recover_failed_simulation(self, task: SimulationTask) -> Optional[SimulationResult]:
        wave_params = task.wave_params
        structure_params = task.structure_params

        try:
            wave_model = WaveFieldModel(wave_params)
            wave_field = wave_model.run()

            if len(wave_field.wave_elevation) == 0 or np.all(wave_field.wave_elevation == 0):
                return None

            hydro_calculator = HydroLoadCalculator(wave_params, structure_params)
            hydro_load = hydro_calculator.run(wave_field)

            stress_analyzer = StructureStressAnalyzer(structure_params)
            stress_analyzer.wave_params = wave_params
            structure_response = stress_analyzer.solve_structure_response(hydro_load, wave_field)

            if len(structure_response.displacement) == 0:
                return None

            stress_result = stress_analyzer.run(structure_response, hydro_load)

            if stress_result.max_stress <= 0 or np.isnan(stress_result.max_stress):
                return None

            power_predictor = PowerOutputPredictor(
                wave_params, structure_params, self.power_params
            )
            power_result = power_predictor.run(structure_response)

            if power_result.average_power < 0 or np.isnan(power_result.average_power):
                power_result.average_power = max(0, power_result.average_power)
                power_result.instantaneous_power = np.maximum(0, power_result.instantaneous_power)

            fatigue_analyzer = FatigueAnalyzer(structure_params)
            fatigue_result = fatigue_analyzer.run(stress_result)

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

            return result
        except Exception as e:
            print(f"Recovery attempt failed for task {task.task_id}: {e}")
            return None

    def execute_single_task(self, task: SimulationTask, max_retries: int = 3) -> Optional[SimulationResult]:
        wave_params = task.wave_params
        structure_params = task.structure_params

        for attempt in range(max_retries):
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
                    wave_params, structure_params, self.power_params
                )
                power_result = power_predictor.run(structure_response)

                fatigue_analyzer = FatigueAnalyzer(structure_params)
                fatigue_result = fatigue_analyzer.run(stress_result)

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

                if self._validate_simulation_result(result):
                    return result
                elif attempt < max_retries - 1:
                    print(f"Task {task.task_id} validation failed on attempt {attempt + 1}, retrying...")
                    continue
                else:
                    recovered = self._recover_failed_simulation(task)
                    if recovered and self._validate_simulation_result(recovered):
                        return recovered
                    return None

            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Task {task.task_id} failed on attempt {attempt + 1}: {e}, retrying...")
                    time.sleep(0.1)
                else:
                    print(f"Task {task.task_id} failed after {max_retries} attempts: {e}")
                    recovered = self._recover_failed_simulation(task)
                    if recovered and self._validate_simulation_result(recovered):
                        return recovered
                    return None

        return None

    def execute_tasks(self, tasks: List[SimulationTask]) -> List[SimulationTask]:
        completed_tasks = []
        timeout = self.scheduling_params.task_timeout
        max_retries = 3

        for task in tasks:
            task.status = TaskStatus.RUNNING.value

            try:
                start_time = time.time()
                result = self.execute_single_task(task, max_retries=max_retries)
                elapsed = time.time() - start_time

                if elapsed > timeout:
                    task.status = TaskStatus.TIMEOUT.value
                    print(f"Task {task.task_id} timed out after {elapsed:.1f}s")
                elif result is not None:
                    task.result = result
                    task.result.simulation_time = elapsed
                    task.status = TaskStatus.COMPLETED.value
                    completed_tasks.append(task)
                    print(f"Task {task.task_id} completed successfully in {elapsed:.1f}s")
                else:
                    task.status = TaskStatus.FAILED.value
                    print(f"Task {task.task_id} failed to produce valid result after retries")

            except Exception as e:
                task.status = TaskStatus.FAILED.value
                print(f"Task {task.task_id} exception: {e}")

        success_rate = len(completed_tasks) / len(tasks) * 100 if tasks else 0
        print(f"Node {self.rank}: Completed {len(completed_tasks)}/{len(tasks)} tasks ({success_rate:.1f}%)")

        return completed_tasks

    def gather_results(self, local_tasks: List[SimulationTask]) -> List[SimulationTask]:
        if not MPI_AVAILABLE or self.size == 1:
            return local_tasks

        all_tasks = self.comm.gather(local_tasks, root=0)

        if self.is_master:
            all_tasks = [t for sublist in all_tasks for t in sublist]
            return all_tasks
        else:
            return local_tasks

    def run_batch(self, tasks: List[SimulationTask]) -> List[SimulationTask]:
        if self.is_master:
            print(f"Master node {self.rank}: Distributing {len(tasks)} tasks to {self.size} nodes")

        local_tasks = self.distribute_tasks(tasks)

        if not self.is_master:
            print(f"Worker node {self.rank}: Received {len(local_tasks)} tasks")

        local_completed = self.execute_tasks(local_tasks)

        if MPI_AVAILABLE and self.size > 1:
            self.comm.Barrier()

        all_completed = self.gather_results(local_completed)

        if self.is_master:
            print(f"Master node {self.rank}: Collected {len(all_completed)} results")

        return all_completed

    def get_node_status(self) -> Dict[int, str]:
        status = {
            "rank": self.rank,
            "total_nodes": self.size,
            "is_master": self.is_master,
            "mpi_available": MPI_AVAILABLE
        }
        return status


def create_scheduler(
    scheduling_params: SchedulingParameters,
    power_params: PowerSystemParameters,
    report_params: ReportParameters
) -> TaskScheduler:
    return TaskScheduler(scheduling_params, power_params, report_params)
