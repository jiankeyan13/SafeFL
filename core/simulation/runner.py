"""Single, algorithm-agnostic Federated Learning Runner for SafeFL v2."""
from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from core.defense import build_defense
from core.simulation.coordinator import AttackCoordinator
from core.simulation.executor import BaseExecutor, create_executor
from core.simulation.server import Server
from core.types import ClientUpdate, ServerContext
from core.utils.config import GlobalConfig
from core.utils.evaluator import evaluate_backdoor, evaluate_clean, evaluate_defense_detection
from core.utils.logger import Logger
from core.utils.lr_schedule import get_lr_from_schedule
from core.utils.registry import bootstrap_registries, build_model
from core.utils.trainer import build_criterion
from data.hub import DataHub


class Runner:
    """Drives the standard 6-step FL round loop without any algorithm-specific branches."""

    def __init__(
        self,
        config: Optional[Dict[str, Any] | GlobalConfig] = None,
        *,
        run_dir: Optional[str] = None,
    ) -> None:
        bootstrap_registries()
        if config is None:
            self.config = GlobalConfig()
        elif isinstance(config, GlobalConfig):
            self.config = config
        else:
            self.config = GlobalConfig.from_dict(config)

        self.device = torch.device(self.config.device)
        self.seed = int(self.config.seed)
        self._set_seed(self.seed)

        self.logger = Logger(
            self.config.logger_config,
            self.config.to_dict(),
            run_dir=run_dir,
        ).start()

        # 1. Attack Coordinator & Defense (instantiate defense first to honor requires_proxy)
        self.coordinator = AttackCoordinator(
            self.config.attack,
            range(self.config.training.num_clients),
            seed=self.seed,
        )
        defense = build_defense(self.config.defense, seed=self.seed)
        if defense.requires_proxy and not self.config.data.enable_proxy:
            self.config.data.enable_proxy = True
            self.logger.info(
                f"Auto-enabled `data.enable_proxy=True` as required by {type(defense).__name__}"
            )

        # 2. Data Hub
        self.hub = DataHub.build(
            self.config.data,
            num_clients=self.config.training.num_clients,
            seed=self.seed,
            exclude_train_indices=self.coordinator.excluded_train_indices,
        )

        # 3. Server
        global_model = build_model(self.config.model, self.hub.spec)
        self._init_checkpoint_round: int = self._load_init_checkpoint(global_model)
        self.server = Server(
            model=global_model,
            device=self.device,
            defense=defense,
            seed=self.seed,
        )

        # 4. Evaluation Loaders
        self.criterion = build_criterion(self.config.client)
        eval_bs = max(self.config.client.batch_size, 128)
        self.clean_eval_loader = self.hub.test().loader(
            batch_size=eval_bs,
            shuffle=False,
            device=self.device,
        )
        self.poisoned_eval_loader = (
            self.coordinator.eval_poisoner.make_eval_loader(
                self.hub, batch_size=eval_bs, device=self.device
            )
            if self.coordinator.eval_poisoner is not None
            else None
        )

        # 5. Homomorphic Executor (Local or Ray)
        self.executor: BaseExecutor = create_executor(
            self.config.parallel,
            data_spec=self.hub.spec,
            model_cfg=self.config.model,
            default_device=self.device,
            seed=self.seed,
            run_dir=self.logger.run_dir,
            info_fn=self.logger.info,
        )

        self.logger.info(
            f"Initialized SafeFL v2 | device={self.device} | clients={self.hub.num_clients} | "
            f"defense={type(self.server.defense).__name__} | "
            f"attack_enabled={self.coordinator.enabled}"
        )
        if self.coordinator.enabled:
            strategies = [s.name for s in self.config.attack.strategies]
            self.logger.info(
                f"Compromised clients ({len(self.coordinator.malicious_ids)}): "
                f"{sorted(self.coordinator.malicious_ids)} | strategies={strategies}"
            )

    def run(self) -> None:
        total_rounds = int(self.config.training.rounds)
        num_select = max(1, int(self.hub.num_clients * self.config.training.clients_fraction))
        lr_round_offset = (
            self._init_checkpoint_round
            if self.config.training.lr_schedule.round_offset is None
            else int(self.config.training.lr_schedule.round_offset)
        )
        if self.config.training.lr_schedule.enabled:
            self.logger.info(
                f"LR schedule enabled: name={self.config.training.lr_schedule.name} | "
                f"gamma={self.config.training.lr_schedule.gamma} | "
                f"round_offset={lr_round_offset}"
            )
        self.logger.info(f">>> Start Training ({total_rounds} rounds)")

        last_round_idx = -1
        last_eval_results: Optional[Dict[str, float]] = None

        try:
            for round_idx in range(total_rounds):
                self.logger.info(f"--- Round {round_idx} / {total_rounds - 1} ---")

                # Step 1: Resolve LR, select participants, and plan tasks
                sched_round_idx = round_idx + lr_round_offset
                sched_total_rounds = total_rounds + lr_round_offset
                round_lr = get_lr_from_schedule(
                    self.config.training.lr_schedule,
                    base_lr=self.config.client.lr,
                    round_idx=sched_round_idx,
                    total_rounds=sched_total_rounds,
                )
                round_mal_lr: Optional[float] = None
                if self.config.attack.malicious_lr is not None:
                    round_mal_lr = get_lr_from_schedule(
                        self.config.training.lr_schedule,
                        base_lr=self.config.attack.malicious_lr,
                        round_idx=sched_round_idx,
                        total_rounds=sched_total_rounds,
                    )
                round_train_cfg = self.config.client.with_overrides(lr=round_lr)
                selected_ids = self.coordinator.select_clients(
                    round_idx, num_select, self.server.select_clients
                )
                tasks = self.coordinator.plan_round(
                    round_idx,
                    selected_ids,
                    round_train_cfg,
                    malicious_lr_override=round_mal_lr,
                )

                active_mal = [t.client_id for t in tasks if t.is_malicious]
                if self.coordinator.enabled:
                    self.logger.info(
                        f"Selected {len(selected_ids)} clients: {selected_ids} "
                        f"(active attackers: {active_mal})"
                    )
                else:
                    self.logger.info(f"Selected {len(selected_ids)} clients: {selected_ids}")

                train_spec = self.hub.spec.dataset.train
                server_ctx = ServerContext(
                    round_idx=round_idx,
                    client_lr=round_lr,
                    device=self.device,
                    train_cfg=round_train_cfg,
                    seed=self.seed,
                    num_classes=self.hub.num_classes,
                    input_shape=(train_spec.input_channels, *train_spec.image_size),
                    proxy_data=self.hub.proxy(),
                    run_dir=self.logger.run_dir,
                )

                # Step 2: Broadcast downlink packet (attaches prev_delta only when needed)
                packet = self.server.broadcast(
                    round_idx=round_idx,
                    lr=round_lr,
                    include_prev_delta=self.coordinator.uses_prev_global_delta,
                    ctx=server_ctx,
                )

                # Step 3: Execute local/attack steps via LocalExecutor or RayExecutor
                raw_results = self.executor.run_round(tasks, packet)

                # Step 4: Persist cross-round attacker states & run optional collusion hook
                updates = self.coordinator.finalize_round(round_idx, raw_results)

                # Step 5: Server defense & global model update
                defense_metrics = self.server.step(updates, server_ctx)
                participant_malicious = {t.client_id: t.is_malicious for t in tasks}
                detection_metrics = evaluate_defense_detection(
                    participant_malicious,
                    self.server.last_client_weights,
                )

                # Step 6: Aggregate round metrics & run global evaluation
                round_metrics = self._aggregate_client_metrics(updates)
                round_metrics["train/lr"] = round_lr
                if round_mal_lr is not None:
                    round_metrics["train/malicious_lr"] = round_mal_lr
                round_metrics.update(defense_metrics)
                round_metrics.update(detection_metrics)
                self.logger.log_metrics(round_metrics, step=round_idx)

                eval_results: Optional[Dict[str, float]] = None
                eval_every = self.config.training.eval_interval
                if (
                    eval_every <= 1
                    or round_idx == 0
                    or (round_idx + 1) % eval_every == 0
                    or round_idx == total_rounds - 1
                ):
                    eval_results = self._run_global_eval(round_idx)

                completed_round = round_idx + 1
                ckpt_every = self.config.training.checkpoint_interval
                ckpt_rounds = self.config.training.checkpoint_rounds
                if (ckpt_every > 0 and completed_round % ckpt_every == 0) or (
                    completed_round in ckpt_rounds
                ):
                    self._save_checkpoint(round_idx, eval_results)

                last_round_idx = round_idx
                if eval_results is not None:
                    last_eval_results = eval_results

            if self.config.training.save_final_model:
                self._save_final_model(last_round_idx, last_eval_results)

            self.logger.info("Training Finished.")
        finally:
            self.executor.shutdown()
            self.hub.evict_device()
            self.logger.close()

    def _load_init_checkpoint(self, model: torch.nn.Module) -> int:
        ckpt_cfg = self.config.training.init_checkpoint
        if not ckpt_cfg:
            return 0
        ckpt_path = os.path.abspath(ckpt_cfg)
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Initial checkpoint not found: {ckpt_path}")

        obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict) and "model_state_dict" in obj:
            state_dict = obj["model_state_dict"]
            ckpt_round = obj.get("round")
            ckpt_metrics = obj.get("metrics") or {}
        elif isinstance(obj, dict) and "state_dict" in obj:
            state_dict = obj["state_dict"]
            ckpt_round = obj.get("round")
            ckpt_metrics = obj.get("metrics") or {}
        elif isinstance(obj, dict):
            state_dict = obj
            ckpt_round = None
            ckpt_metrics = {}
        else:
            raise ValueError(
                f"Unsupported checkpoint format at {ckpt_path}: expected dict, got {type(obj).__name__}"
            )

        model.load_state_dict(state_dict, strict=True)
        meta_parts = []
        if ckpt_round is not None:
            meta_parts.append(f"round={ckpt_round}")
        if "accuracy" in ckpt_metrics:
            meta_parts.append(f"acc={ckpt_metrics['accuracy']:.4f}")
        meta_str = f" ({', '.join(meta_parts)})" if meta_parts else ""
        self.logger.info(f"[Checkpoint] Loaded initial model weights from {ckpt_path}{meta_str}")
        return int(ckpt_round) if ckpt_round is not None else 0

    def _build_checkpoint_payload(
        self,
        round_idx: int,
        eval_results: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        return {
            "round": round_idx + 1,
            "round_idx": round_idx,
            "dataset": self.config.data.dataset,
            "model": self.config.model.name,
            "defense": self.config.defense.name,
            "attack_enabled": self.coordinator.enabled,
            "init_checkpoint": self.config.training.init_checkpoint,
            "model_state_dict": {
                k: v.detach().cpu() for k, v in self.server.global_model.state_dict().items()
            },
            "metrics": dict(eval_results) if eval_results is not None else {},
            "config": self.config.to_dict(),
        }

    def _save_checkpoint(
        self,
        round_idx: int,
        eval_results: Optional[Dict[str, float]] = None,
    ) -> str:
        completed_round = round_idx + 1
        ckpt_dir = os.path.abspath(self.config.training.checkpoint_dir)
        os.makedirs(ckpt_dir, exist_ok=True)
        filename = self.config.training.checkpoint_name_template.format(
            round=completed_round,
            round_idx=round_idx,
            dataset=self.config.data.dataset,
            defense=self.config.defense.name,
            model=self.config.model.name,
        )
        ckpt_path = os.path.join(ckpt_dir, filename)
        torch.save(self._build_checkpoint_payload(round_idx, eval_results), ckpt_path)
        self.logger.info(f"[Checkpoint] Saved round {completed_round} checkpoint to {ckpt_path}")
        return ckpt_path

    def _save_final_model(
        self,
        round_idx: int,
        eval_results: Optional[Dict[str, float]] = None,
    ) -> str:
        if self.config.training.final_model_path:
            save_path = os.path.abspath(self.config.training.final_model_path)
        else:
            save_path = os.path.join(self.logger.run_dir, "final_model.pt")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(self._build_checkpoint_payload(round_idx, eval_results), save_path)
        self.logger.info(f"[Checkpoint] Saved final model to {save_path}")
        return save_path

    def _run_global_eval(self, round_idx: int) -> Dict[str, float]:
        results = evaluate_clean(
            self.server.global_model,
            self.clean_eval_loader,
            self.criterion,
            self.device,
        )
        if self.poisoned_eval_loader is not None:
            results.update(
                evaluate_backdoor(
                    self.server.global_model,
                    self.poisoned_eval_loader,
                    self.criterion,
                    self.device,
                )
            )

        prefixed = {f"global/{k}": v for k, v in results.items()}
        self.logger.log_metrics(prefixed, step=round_idx)

        summary = f"accuracy: {results['accuracy']:.4f} | loss: {results.get('loss', 0.0):.4f}"
        if "asr" in results:
            summary += f" | asr: {results['asr']:.4f} | backdoor_acc: {results['backdoor_acc']:.4f}"
        self.logger.info(f"[Global Eval] {summary}")
        return results

    @staticmethod
    def _aggregate_client_metrics(updates: List[ClientUpdate]) -> Dict[str, float]:
        if not updates:
            return {}

        all_keys = {k for u in updates for k in u.metrics.keys()}
        aggregated: Dict[str, float] = {}
        for key in sorted(all_keys):
            pairs = [(u.metrics[key], max(u.num_samples, 1)) for u in updates if key in u.metrics]
            tot_w = sum(w for _, w in pairs)
            if tot_w <= 0:
                continue
            val = sum(v * w for v, w in pairs) / tot_w
            metric_name = f"train/avg_{key}" if "/" not in key else f"train/{key}"
            aggregated[metric_name] = val
        return aggregated

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)
