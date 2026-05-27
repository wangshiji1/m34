"""
波浪能发电仿真系统 - 海况参数模板管理器

支持海况/结构参数模板的保存、加载和管理：
- 模板保存为JSON格式
- 模板分类管理（海况模板、结构模板、完整模板
- 快速复用历史配置
- 模板导入导出
"""

import os
import json
import uuid
import shutil
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum

from .models import (
    WaveParameters,
    StructureParameters,
    PowerSystemParameters,
    WaveSpectrumType,
    DeviceType
)


class TemplateType(Enum):
    WAVE = "wave"
    STRUCTURE = "structure"
    POWER = "power"
    FULL = "full"


@dataclass
class SimulationTemplate:
    """仿真模板"""
    template_id: str
    name: str
    description: str
    template_type: TemplateType
    created_at: str
    updated_at: str
    data: Dict[str, Any]
    tags: List[str] = field(default_factory=list)


class ConfigurationTemplateManager:
    """配置模板管理器"""

    def __init__(self, template_dir: str = "./templates"):
        self.template_dir = template_dir
        self._template_dir = os.path.abspath(template_dir)
        self._ensure_directories()
        self._templates: Dict[str, SimulationTemplate] = {}
        self._load_all_templates()

    def _ensure_directories(self) -> None:
        for subdir in ["wave", "structure", "power", "full"]:
            dir_path = os.path.join(self._template_dir, subdir)
            os.makedirs(dir_path, exist_ok=True)

    def _get_template_path(self, template: SimulationTemplate) -> str:
        return os.path.join(
            self._template_dir,
            template.template_type.value,
            f"{template.template_id}.json"
        )

    def _serialize_wave_params(self, params: WaveParameters) -> Dict[str, Any]:
        return {
            "spectrum_type": params.spectrum_type.value,
            "significant_wave_height": params.significant_wave_height,
            "peak_period": params.peak_period,
            "gamma": params.gamma,
            "wave_direction": params.wave_direction,
            "directional_spreading": params.directional_spreading,
            "water_depth": params.water_depth,
            "simulation_duration": params.simulation_duration,
            "time_step": params.time_step
        }

    def _deserialize_wave_params(self, data: Dict[str, Any]) -> WaveParameters:
        return WaveParameters(
            spectrum_type=WaveSpectrumType(data.get("spectrum_type", "JONSWAP")),
            significant_wave_height=data.get("significant_wave_height", 2.5),
            peak_period=data.get("peak_period", 8.0),
            gamma=data.get("gamma", 3.3),
            wave_direction=data.get("wave_direction", 0.0),
            directional_spreading=data.get("directional_spreading", 30.0),
            water_depth=data.get("water_depth", 50.0),
            simulation_duration=data.get("simulation_duration", 600.0),
            time_step=data.get("time_step", 0.1)
        )

    def _serialize_structure_params(self, params: StructureParameters) -> Dict[str, Any]:
        return {
            "device_type": params.device_type.value,
            "buoy_radius": params.buoy_radius,
            "draft": params.draft,
            "mass": params.mass,
            "damping_coefficient": params.damping_coefficient,
            "stiffness_coefficient": params.stiffness_coefficient,
            "pto_damping": params.pto_damping,
            "yield_strength": params.yield_strength,
            "elastic_modulus": params.elastic_modulus,
            "fatigue_strength_coefficient": params.fatigue_strength_coefficient,
            "sn_curve_slope": params.sn_curve_slope,
            "moment_of_inertia": params.moment_of_inertia
        }

    def _deserialize_structure_params(self, data: Dict[str, Any]) -> StructureParameters:
        return StructureParameters(
            device_type=DeviceType(data.get("device_type", "point_absorber")),
            buoy_radius=data.get("buoy_radius", 5.0),
            draft=data.get("draft", 3.0),
            mass=data.get("mass", 50000.0),
            damping_coefficient=data.get("damping_coefficient", 2000.0),
            stiffness_coefficient=data.get("stiffness_coefficient", 1500.0),
            pto_damping=data.get("pto_damping", 1500.0),
            yield_strength=data.get("yield_strength", 2.5e8),
            elastic_modulus=data.get("elastic_modulus", 2.1e11),
            fatigue_strength_coefficient=data.get("fatigue_strength_coefficient", 1.5e8),
            sn_curve_slope=data.get("sn_curve_slope", 4.0),
            moment_of_inertia=data.get("moment_of_inertia", 0.05)
        )

    def _serialize_power_params(self, params: PowerSystemParameters) -> Dict[str, Any]:
        return {
            "pto_efficiency": params.pto_efficiency,
            "generator_efficiency": params.generator_efficiency,
            "transmission_efficiency": params.transmission_efficiency,
            "rated_power": params.rated_power,
            "cut_in_speed": params.cut_in_speed,
            "cut_out_speed": params.cut_out_speed
        }

    def _deserialize_power_params(self, data: Dict[str, Any]) -> PowerSystemParameters:
        return PowerSystemParameters(
            pto_efficiency=data.get("pto_efficiency", 0.85),
            generator_efficiency=data.get("generator_efficiency", 0.92),
            transmission_efficiency=data.get("transmission_efficiency", 0.90),
            rated_power=data.get("rated_power", 50000.0),
            cut_in_speed=data.get("cut_in_speed", 0.1),
            cut_out_speed=data.get("cut_out_speed", 5.0)
        )

    def save_wave_template(
        self,
        name: str,
        params: WaveParameters,
        description: str = "",
        tags: Optional[List[str]] = None
    ) -> SimulationTemplate:
        template_id = str(uuid.uuid4())[:8]
        now = datetime.now().isoformat()

        template = SimulationTemplate(
            template_id=template_id,
            name=name,
            description=description,
            template_type=TemplateType.WAVE,
            created_at=now,
            updated_at=now,
            data=self._serialize_wave_params(params),
            tags=tags or []
        )

        self._save_template(template)
        return template

    def save_structure_template(
        self,
        name: str,
        params: StructureParameters,
        description: str = "",
        tags: Optional[List[str]] = None
    ) -> SimulationTemplate:
        template_id = str(uuid.uuid4())[:8]
        now = datetime.now().isoformat()

        template = SimulationTemplate(
            template_id=template_id,
            name=name,
            description=description,
            template_type=TemplateType.STRUCTURE,
            created_at=now,
            updated_at=now,
            data=self._serialize_structure_params(params),
            tags=tags or []
        )

        self._save_template(template)
        return template

    def save_power_template(
        self,
        name: str,
        params: PowerSystemParameters,
        description: str = "",
        tags: Optional[List[str]] = None
    ) -> SimulationTemplate:
        template_id = str(uuid.uuid4())[:8]
        now = datetime.now().isoformat()

        template = SimulationTemplate(
            template_id=template_id,
            name=name,
            description=description,
            template_type=TemplateType.POWER,
            created_at=now,
            updated_at=now,
            data=self._serialize_power_params(params),
            tags=tags or []
        )

        self._save_template(template)
        return template

    def save_full_template(
        self,
        name: str,
        wave_params: WaveParameters,
        structure_params: StructureParameters,
        power_params: PowerSystemParameters,
        description: str = "",
        tags: Optional[List[str]] = None
    ) -> SimulationTemplate:
        template_id = str(uuid.uuid4())[:8]
        now = datetime.now().isoformat()

        template = SimulationTemplate(
            template_id=template_id,
            name=name,
            description=description,
            template_type=TemplateType.FULL,
            created_at=now,
            updated_at=now,
            data={
                "wave": self._serialize_wave_params(wave_params),
                "structure": self._serialize_structure_params(structure_params),
                "power": self._serialize_power_params(power_params)
            },
            tags=tags or []
        )

        self._save_template(template)
        return template

    def _save_template(self, template: SimulationTemplate) -> None:
        filepath = self._get_template_path(template)

        template_dict = {
            "template_id": template.template_id,
            "name": template.name,
            "description": template.description,
            "template_type": template.template_type.value,
            "created_at": template.created_at,
            "updated_at": template.updated_at,
            "data": template.data,
            "tags": template.tags
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(template_dict, f, indent=2,
                      ensure_ascii=False)

        self._templates[template.template_id] = template

    def load_wave_template(self, template_id: str) -> Optional[WaveParameters]:
        template = self._get_template(template_id)
        if template and template.template_type == TemplateType.WAVE:
            return self._deserialize_wave_params(template.data)
        return None

    def load_structure_template(self, template_id: str) -> Optional[StructureParameters]:
        template = self._get_template(template_id)
        if template and template.template_type == TemplateType.STRUCTURE:
            return self._deserialize_structure_params(template.data)
        return None

    def load_power_template(self, template_id: str) -> Optional[PowerSystemParameters]:
        template = self._get_template(template_id)
        if template and template.template_type == TemplateType.POWER:
            return self._deserialize_power_params(template.data)
        return None

    def load_full_template(self, template_id: str) -> Optional[Dict[str, Any]]:
        template = self._get_template(template_id)
        if template and template.template_type == TemplateType.FULL:
            return {
                "wave": self._deserialize_wave_params(template.data["wave"]),
                "structure": self._deserialize_structure_params(template.data["structure"]),
                "power": self._deserialize_power_params(template.data["power"])
            }
        return None

    def _get_template(self, template_id: str) -> Optional[SimulationTemplate]:
        if template_id in self._templates:
            return self._templates[template_id]

        for template_type in TemplateType:
            filepath = os.path.join(self._template_dir, template_type.value, f"{template_id}.json")
            if os.path.exists(filepath):
                return self._load_template_file(filepath)

        return None

    def _load_template_file(self, filepath: str) -> Optional[SimulationTemplate]:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            template = SimulationTemplate(
                template_id=data["template_id"],
                name=data["name"],
                description=data.get("description", ""),
                template_type=TemplateType(data["template_type"]),
                created_at=data.get("created_at", ""),
                updated_at=data.get("updated_at", ""),
                data=data["data"],
                tags=data.get("tags", [])
            )

            self._templates[template.template_id] = template
            return template
        except Exception as e:
            print(f"加载模板失败: {e}")
            return None

    def _load_all_templates(self) -> None:
        for template_type in TemplateType:
            dir_path = os.path.join(self._template_dir, template_type.value)
            if os.path.exists(dir_path):
                for filename in os.listdir(dir_path):
                    if filename.endswith('.json'):
                        filepath = os.path.join(dir_path, filename)
                        self._load_template_file(filepath)

    def list_templates(
        self,
        template_type: Optional[TemplateType] = None,
        tags: Optional[List[str]] = None
    ) -> List[SimulationTemplate]:
        self._load_all_templates()

        templates = list(self._templates.values())

        if template_type is not None:
            templates = [t for t in templates if t.template_type == template_type]

        if tags:
            templates = [t for t in templates if any(tag in t.tags for tag in tags)]

        return sorted(templates, key=lambda t: t.created_at, reverse=True)

    def delete_template(self, template_id: str) -> bool:
        template = self._get_template(template_id)
        if template:
            filepath = self._get_template_path(template)
            if os.path.exists(filepath):
                os.remove(filepath)
            if template_id in self._templates:
                del self._templates[template_id]
            return True
        return False

    def update_template(
        self,
        template_id: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None
    ) -> Optional[SimulationTemplate]:
        template = self._get_template(template_id)
        if template:
            if name is not None:
                template.name = name
            if description is not None:
                template.description = description
            if tags is not None:
                template.tags = tags
            template.updated_at = datetime.now().isoformat()
            self._save_template(template)
            return template
        return None

    def export_template(self, template_id: str, export_path: str) -> bool:
        template = self._get_template(template_id)
        if template:
            src_path = self._get_template_path(template)
            shutil.copy2(src_path, export_path)
            return True
        return False

    def import_template(self, import_path: str) -> Optional[SimulationTemplate]:
        try:
            template = self._load_template_file(import_path)
            if template:
                self._save_template(template)
                return template
        except Exception as e:
            print(f"导入模板失败: {e}")
        return None

    def create_default_templates(self) -> None:
        wave_params = WaveParameters(
            spectrum_type=WaveSpectrumType.JONSWAP,
            significant_wave_height=2.5,
            peak_period=8.0,
            gamma=3.3,
            water_depth=50.0,
            simulation_duration=600.0,
            time_step=0.1
        )
        self.save_wave_template(
            "默认海况-常规",
            wave_params,
            "适用于常规海况的默认配置",
            ["默认", "常规海况"]
        )

        structure_params = StructureParameters(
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
        )
        self.save_structure_template(
            "默认结构-点吸收式",
            structure_params,
            "标准点吸收式波浪能装置",
            ["默认", "点吸收式"]
        )

        extreme_wave = WaveParameters(
            spectrum_type=WaveSpectrumType.JONSWAP,
            significant_wave_height=5.0,
            peak_period=12.0,
            gamma=2.0,
            water_depth=50.0,
            simulation_duration=600.0,
            time_step=0.05
        )
        self.save_wave_template(
            "极端海况-风暴",
            extreme_wave,
            "极端风暴海况配置",
            ["极端", "风暴"]
        )

        print("默认模板已创建完成！")

    def print_template_list(self, templates: Optional[List[SimulationTemplate]] = None) -> None:
        if templates is None:
            templates = self.list_templates()

        if not templates:
            print("暂无模板！")
            return

        type_names = {
            TemplateType.WAVE: "海况",
            TemplateType.STRUCTURE: "结构",
            TemplateType.POWER: "功率",
            TemplateType.FULL: "完整"
        }

        print(f"{'ID':<10} {'名称':<20} {'类型':<8} {'描述':<30} {'标签'}")
        print("-" * 100)

        for template in templates:
            type_name = type_names.get(template.template_type, "未知")
            tags_str = ", ".join(template.tags[:3])
            print(f"{template.template_id:<10} {template.name:<20} {type_name:<8} {template.description[:30]:<30} {tags_str}")


def create_template_manager(template_dir: str = "./templates") -> ConfigurationTemplateManager:
    return ConfigurationTemplateManager(template_dir)
