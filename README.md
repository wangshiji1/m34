# 波浪能发电仿真系统

基于Python + MPI并行框架的波浪能发电装置仿真系统，支持多海况批量仿真和分布式任务调度。

## 系统架构

```
m34/
├── src/
│   ├── __init__.py           # 模块导出
│   ├── models.py             # 数据模型定义
│   ├── wave_field.py         # 波浪场建模模块
│   ├── hydro_load.py         # 水动力载荷计算模块
│   ├── structure_stress.py   # 结构应力仿真模块
│   ├── power_output.py       # 功率输出预测模块
│   ├── fatigue_analysis.py   # 疲劳分析模块
│   ├── task_scheduler.py     # MPI任务调度模块
│   ├── simulation_manager.py # 批量仿真管理器
│   ├── report_generator.py   # 海洋工程仿真报告生成器
│   └── config_loader.py      # 配置加载器
├── config.yaml               # 仿真配置文件
├── main.py                   # 主程序入口
├── run_mpi.py                # MPI启动脚本
└── requirements.txt          # 依赖列表
```

## 功能模块

### 1. 波浪场建模 (WaveField)
- 支持三种波浪谱：JONSWAP、Pierson-Moskowitz、Bretschneider
- 不规则波模拟，方向波谱
- 输出：波面升高、水质点速度、加速度、波浪能量

### 2. 水动力载荷计算 (HydroLoad)
- 基于势流理论和Morison方程
- 计算激励力、辐射力、静水恢复力
- 考虑附加质量和辐射阻尼

### 3. 结构应力仿真 (StructureStress)
- 梁弯曲理论和薄壁结构理论
- 应力分量计算、Von Mises等效应力
- 应力集中系数、安全系数评估

### 4. 功率输出预测 (PowerOutput)
- PTO系统建模
- 瞬时/平均/峰值功率计算
- 容量因子、年发电量估算

### 5. 疲劳分析 (FatigueAnalysis)
- 雨流计数法
- S-N曲线和Miner累积损伤准则
- 疲劳寿命预测

### 6. 任务调度 (TaskScheduler)
- MPI分布式并行
- 支持轮询、负载均衡、分层调度策略
- 节点状态监控

### 7. 批量仿真 (SimulationManager)
- 多海况参数组合生成
- 任务自动分配和执行
- 结果汇总和功率矩阵生成

### 8. 报告生成 (ReportGenerator)
- HTML/TXT格式输出
- 专业海洋工程仿真报告
- 包含图表、数据表和结论建议

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 单海况仿真

```bash
# 使用默认配置
python main.py

# 指定配置文件
python main.py --config config.yaml

# 指定报告格式
python main.py --format html
```

### 批量海况仿真

```bash
# 默认批量仿真
python main.py --batch

# 指定海况范围
python main.py --batch --hmin 1.0 --hmax 4.0 --tmin 5.0 --tmax 12.0
```

### MPI并行仿真

```bash
# 4进程并行仿真
mpirun -np 4 python run_mpi.py --batch

# 指定海况范围
mpirun -np 4 python run_mpi.py --batch --hmin 1.0 --hmax 5.0 --tmin 4.0 --tmax 15.0
```

## 配置说明

### 海浪参数 (wave)
- `spectrum_type`: 波浪谱类型 (JONSWAP/Pierson_Moskowitz/Bretschneider)
- `significant_wave_height`: 有效波高 (m)
- `peak_period`: 谱峰周期 (s)
- `gamma`: JONSWAP峰值增强因子
- `water_depth`: 水深 (m)
- `simulation_duration`: 仿真时长 (s)
- `time_step`: 时间步长 (s)

### 装置结构参数 (structure)
- `device_type`: 装置类型 (point_absorber/oscillating_water_column/overtopping)
- `buoy_radius`: 浮体半径 (m)
- `draft`: 吃水深度 (m)
- `mass`: 浮体质量 (kg)
- `pto_damping`: PTO阻尼系数 (N·s/m)
- `yield_strength`: 屈服强度 (Pa)
- `elastic_modulus`: 弹性模量 (Pa)

### 功率系统参数 (power_system)
- `pto_efficiency`: PTO效率
- `generator_efficiency`: 发电机效率
- `rated_power`: 额定功率 (W)

### 调度参数 (scheduling)
- `strategy`: 调度策略 (round_robin/load_balanced/hierarchical)
- `max_tasks_per_node`: 每节点最大任务数

## 输出结果

仿真完成后，在 `simulation_results` 目录生成：
- 仿真报告 (HTML/TXT)
- 包含波浪场分析、水动力载荷、结构应力、功率预测、疲劳评估

## 技术特点

1. **物理模型完整**：涵盖波浪场建模、水动力、结构力学、功率转换全流程
2. **并行计算**：基于MPI的分布式架构，支持大规模并行仿真
3. **批量处理**：自动生成多海况参数组合，支持批量仿真
4. **专业报告**：生成符合海洋工程标准的专业仿真报告
5. **灵活配置**：YAML配置文件，支持多种装置类型和海况
