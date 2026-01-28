UAB-TD/

│

├── main.py                # 项目入口：串联所有流程

├── requirements.txt       # 依赖包

│

├── src/

│   ├── __init__.py

│   ├── config.py          # 超参数配置（集中管理）

│   ├── utils.py           # 工具类：标准化、随机种子、设备管理

│   ├── models.py          # 代理模型(EnergyNet)与Flow Matching网络

│   └── flow.py            # 流匹配训练 Loss 与 ODE 推理求解器
