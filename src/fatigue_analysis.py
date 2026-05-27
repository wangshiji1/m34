"""
波浪能发电仿真系统 - 疲劳分析模块

基于雨流计数法和Miner累积损伤准则进行疲劳寿命分析：
- 应力循环计数（改进的雨流计数法）
- 平均应力修正（Goodman、Gerber、Soderberg）
- 疲劳损伤率计算
- 疲劳寿命预测
- 累积损伤评估
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from .models import StructureParameters, StructureStressResult, FatigueResult


class FatigueAnalyzer:
    """
    疲劳分析器

    基于S-N曲线和Miner累积损伤准则，计算结构在波浪载荷作用下的疲劳损伤。
    支持雨流计数法进行应力循环识别。
    """

    def __init__(self, params: StructureParameters):
        self.params = params
        self._validate_params()

    def _validate_params(self):
        if self.params.fatigue_strength_coefficient <= 0:
            raise ValueError("疲劳强度系数必须大于0")
        if self.params.sn_curve_slope <= 1:
            raise ValueError("S-N曲线斜率必须大于1")

    def _detect_peaks_valleys(self, stress_history: np.ndarray) -> np.ndarray:
        peaks_valleys = []
        n = len(stress_history)

        if n < 3:
            return np.array(stress_history)

        stress_history = np.array(stress_history)
        stress_history = np.nan_to_num(stress_history, nan=0.0, posinf=0.0, neginf=0.0)

        threshold = np.std(stress_history) * 0.01

        peaks_valleys.append(stress_history[0])

        for i in range(1, n - 1):
            prev = stress_history[i - 1]
            curr = stress_history[i]
            next_val = stress_history[i + 1]

            if abs(curr - prev) < threshold and abs(curr - next_val) < threshold:
                continue

            if (curr > prev and curr >= next_val) or (curr < prev and curr <= next_val):
                peaks_valleys.append(curr)

        peaks_valleys.append(stress_history[-1])

        return np.array(peaks_valleys)

    def _rainflow_counting_standard(self, peaks_valleys: np.ndarray) -> List[Tuple[float, float]]:
        cycles = []
        points = peaks_valleys.tolist()

        if len(points) < 4:
            for i in range(len(points) - 1):
                stress_range = abs(points[i + 1] - points[i])
                mean_stress = (points[i] + points[i + 1]) / 2
                cycles.append((stress_range, mean_stress))
            return cycles

        extracted = True
        while extracted:
            extracted = False
            i = 0
            while i < len(points) - 3:
                s1 = abs(points[i + 1] - points[i])
                s2 = abs(points[i + 2] - points[i + 1])
                s3 = abs(points[i + 3] - points[i + 2])

                if s1 <= s2 and s2 >= s3:
                    range_stress = s2
                    mean_stress = (points[i + 1] + points[i + 2]) / 2
                    cycles.append((range_stress, mean_stress))

                    points.pop(i + 1)
                    points.pop(i + 1)
                    extracted = True
                else:
                    i += 1

        for i in range(len(points) - 1):
            stress_range = abs(points[i + 1] - points[i])
            mean_stress = (points[i] + points[i + 1]) / 2
            if stress_range > 0:
                cycles.append((stress_range, mean_stress))

        return cycles

    def rainflow_counting(self, stress_history: np.ndarray) -> List[Tuple[float, float]]:
        if len(stress_history) < 2:
            return []

        peaks_valleys = self._detect_peaks_valleys(stress_history)

        if len(peaks_valleys) < 2:
            return []

        cycles = self._rainflow_counting_standard(peaks_valleys)

        cycles = [(r, m) for r, m in cycles if r > 0]

        return cycles

    def _apply_goodman_correction(
        self,
        stress_range: float,
        mean_stress: float
    ) -> float:
        ultimate_strength = self.params.yield_strength * 1.5
        if ultimate_strength <= 0:
            return stress_range

        if mean_stress >= ultimate_strength:
            return stress_range

        if mean_stress > 0:
            corrected_range = stress_range / (1 - mean_stress / ultimate_strength)
        else:
            corrected_range = stress_range

        max_range = ultimate_strength * 2
        return min(corrected_range, max_range)

    def _apply_gerber_correction(
        self,
        stress_range: float,
        mean_stress: float
    ) -> float:
        ultimate_strength = self.params.yield_strength * 1.5
        if ultimate_strength <= 0:
            return stress_range

        if mean_stress >= ultimate_strength:
            return stress_range

        if mean_stress > 0:
            ratio = mean_stress / ultimate_strength
            corrected_range = stress_range / (1 - ratio ** 2)
        else:
            corrected_range = stress_range

        max_range = ultimate_strength * 2
        return min(corrected_range, max_range)

    def apply_mean_stress_correction(
        self,
        stress_range: float,
        mean_stress: float
    ) -> float:
        if mean_stress <= 0:
            return stress_range

        if self.params.yield_strength < 5e8:
            return self._apply_goodman_correction(stress_range, mean_stress)
        else:
            return self._apply_gerber_correction(stress_range, mean_stress)

    def count_stress_cycles(
        self,
        stress_history: np.ndarray
    ) -> Dict[float, int]:
        cycles = self.rainflow_counting(stress_history)

        stress_cycles = {}
        for range_stress, mean_stress in cycles:
            corrected_range = self.apply_mean_stress_correction(range_stress, mean_stress)

            bins = np.logspace(np.log10(1e3), np.log10(1e9), 100)
            if corrected_range > 0:
                idx = np.digitize(corrected_range, bins)
                key = bins[min(idx, len(bins) - 1)]
            else:
                key = 1e3

            if key in stress_cycles:
                stress_cycles[key] += 1
            else:
                stress_cycles[key] = 1

        return stress_cycles

    def calculate_sn_curve(self, stress_range: float) -> float:
        K = self.params.fatigue_strength_coefficient
        m = self.params.sn_curve_slope

        if stress_range <= 0:
            return float('inf')

        endurance_limit = K * 1e-3
        if stress_range < endurance_limit:
            return float('inf')

        N = (K / stress_range) ** m
        return N

    def calculate_damage_rate(
        self,
        stress_cycles: Dict[float, int]
    ) -> float:
        total_damage = 0.0

        for stress_range, cycle_count in stress_cycles.items():
            allowable_cycles = self.calculate_sn_curve(stress_range)
            if allowable_cycles > 0 and allowable_cycles != float('inf'):
                damage = cycle_count / allowable_cycles
                total_damage += damage

        return total_damage

    def calculate_fatigue_life(
        self,
        damage_rate: float,
        simulation_duration: float
    ) -> float:
        if damage_rate <= 0:
            return 100.0

        damage_per_second = damage_rate / simulation_duration
        fatigue_life_seconds = 1.0 / damage_per_second
        fatigue_life_years = fatigue_life_seconds / (365 * 24 * 3600)

        return min(fatigue_life_years, 100.0)

    def calculate_cumulative_damage(
        self,
        stress_cycles: Dict[float, int]
    ) -> float:
        return self.calculate_damage_rate(stress_cycles)

    def _calculate_equivalent_stress_range(
        self,
        cycles: List[Tuple[float, float]]
    ) -> float:
        if not cycles:
            return 0.0

        m = self.params.sn_curve_slope
        total_cycles = len(cycles)

        if total_cycles == 0:
            return 0.0

        sum_power = 0.0
        for range_stress, mean_stress in cycles:
            corrected_range = self.apply_mean_stress_correction(range_stress, mean_stress)
            sum_power += corrected_range ** m

        equivalent_range = (sum_power / total_cycles) ** (1.0 / m)
        return equivalent_range

    def run(self, stress_result: StructureStressResult) -> FatigueResult:
        von_mises_stress = stress_result.von_mises_stress

        von_mises_stress = np.nan_to_num(von_mises_stress, nan=0.0, posinf=0.0, neginf=0.0)

        stress_std = np.std(von_mises_stress)
        if stress_std < 1e3:
            return FatigueResult(
                stress_cycles={},
                damage_rate=0.0,
                fatigue_life=50.0,
                cumulative_damage=0.0,
                rainflow_cycles=[]
            )

        stress_cycles = self.count_stress_cycles(von_mises_stress)
        rainflow_cycles = self.rainflow_counting(von_mises_stress)
        damage_rate = self.calculate_damage_rate(stress_cycles)

        simulation_duration = stress_result.time[-1] if len(stress_result.time) > 0 else 1.0
        fatigue_life = self.calculate_fatigue_life(damage_rate, simulation_duration)
        cumulative_damage = self.calculate_cumulative_damage(stress_cycles)

        return FatigueResult(
            stress_cycles=stress_cycles,
            damage_rate=damage_rate,
            fatigue_life=fatigue_life,
            cumulative_damage=cumulative_damage,
            rainflow_cycles=rainflow_cycles
        )


def analyze_fatigue(
    params: StructureParameters,
    stress_result: StructureStressResult
) -> FatigueResult:
    analyzer = FatigueAnalyzer(params)
    return analyzer.run(stress_result)
