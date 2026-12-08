# SafeFL Hydra 配置说明

`configs/` 使用 Hydra config groups 管理实验配置。入口是项目根目录的 `main.py`。

## 目录

```text
configs/
  config.yaml
  dataset/
  partitioner/
  model/
  defense/
  attack/
  training/
  logging/
```

## 运行

```bash
python main.py
python main.py attack=batman defense=fltrust
python main.py parallel.backend=local training.rounds=5 attack=badnets defense=fedavg logging=local
python main.py training.rounds=10 training.eval_interval=5 client.lr=0.05 attack.malicious_lr=0.03
```

> 说明：
> - `attack`、`defense`、`dataset`、`model`、`partitioner` 均正交解耦，直接在命令行组合或使用 `-m` 扫网格即可。
> - `FLTrust` 等需要服务端根数据的防御声明了 `requires_proxy = True`，选中 `defense=fltrust` 时框架会自动开启 `data.enable_proxy=true`。

## 多实验

```bash
python main.py -m defense=fedavg,fltrust,flame seed=1,2,3
```

Hydra 负责 YAML 加载、配置组合、命令行覆盖和 sweep。SafeFL 内部配置结构位于 `core/utils/config.py`。
