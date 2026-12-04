# Dual-Head Trainer

同一批特征上交替训练 **颜色（color / red-green-blue）** 和 **材质（material / metal-wood-plastic）**
两个线性 softmax 分类头。两个头共享内置的 192×64 特征矩阵，标签由确定性的 NumPy 数据生成器内置。

## 关键行为

- **单步训练**：`POST /api/step`，只对当前头做一步 Adam。
- **切换头**：`POST /api/switch`。切换顺序为：
  1. 把源头的 Adam 状态（m_w / v_w / m_b / v_b / step）原子写入磁盘；
  2. 从磁盘读回已训练目标头的状态，并校验形状与步数（从未训练过的目标头从零状态开始）；
  3. 两步都成功后才把目标状态设为常驻，丢弃源状态引用。
- **内存**：稳态下只有当前头的一份 Adam 状态在内存里；闲置头状态在 `STATE_DIR` 的 `.npz` 文件中。
  切换时峰值 = 两份状态短暂并存时的字节数，记录在 `last_switch.peak_bytes`。
- **失败语义**：
  - 源头存盘失败 → 不改变任何状态，源头继续用内存中的优化器状态训练；
  - 已训练目标头读不回（文件缺失 / 损坏 / 形状不符 / 步数不符）→ 切换中止，源头同样保持原进度。
- **一致性**：切回后的权重与优化器更新和「从不卸载状态」的训练完全逐位相等（`tests/test_engine.py` 里用 `ReferenceTrainer` 对照）。

## 运行

```bash
docker compose up --build
# 打开 http://localhost:8000
```

状态持久化到命名卷 `head-state`（容器内 `/data/head_state`）。权重本身不落盘，所以进程重启后从零开始，
启动时会清理上一次会话遗留的状态文件，避免把旧优化器状态套到新权重上。

## 本地开发 / 测试

```bash
python3 -m pip install -r requirements.txt pytest httpx
python3 -m pytest
```

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 训练页 |
| GET | `/api/state` | 当前头、各头步数/精度、内存占用、最近一次切换 |
| POST | `/api/step` | `{"head": null}` 对当前头单步训练；指定非当前头返回 409 |
| POST | `/api/switch` | `{"head": "color"\|"material"}` |
| POST | `/api/reset` | 清零权重、步数与状态文件 |
| GET | `/healthz` | 健康检查 |
