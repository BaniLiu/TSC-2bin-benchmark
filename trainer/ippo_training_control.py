"""Validation-driven schedule for IPPO schedule v2.

Ported from MacLight-benchmark ``train/ippo_training_control.py``; the rule
values are read from ``configs/experiments/T1_M_B_Static_IPPO_v2.json``
instead of being hard-coded. Lower validation TTT is better.

Three separate references are kept:
* ``best_checkpoint_score``: any strictly lower valid score saves ``best``.
* ``early_stop_reference``: reset only by an improvement of at least
  ``significant_improvement_fraction``; ``patience`` consecutive non-significant
  validations stop training once ``episode >= min_episodes``.
* ``scheduler_reference``: active from ``lr_start_episode``; ``lr_patience``
  non-significant validations halve every optimizer LR (floor ``lr_min``).
``max_episodes`` is a hard cap.
"""

from dataclasses import asdict, dataclass, field
import math


@dataclass(frozen=True)
class ScheduleRules:
    validation_interval: int = 25
    min_episodes: int = 300
    max_episodes: int = 1000
    significant_improvement_fraction: float = 0.005
    early_stop_patience: int = 8
    lr_start_episode: int = 200
    lr_patience: int = 4
    lr_factor: float = 0.5
    lr_min: float = 2.5e-5

    @classmethod
    def from_config(cls, config, max_episodes=None, validation_interval=None):
        lr = config["lr_schedule"]
        return cls(
            validation_interval=validation_interval or config["validation_interval_episodes"],
            min_episodes=config["min_episodes"],
            max_episodes=max_episodes or config["max_episodes"],
            significant_improvement_fraction=config["significant_improvement_fraction"],
            early_stop_patience=config["early_stop_patience_validations"],
            lr_start_episode=lr["start_episode"], lr_patience=lr["patience_validations"],
            lr_factor=lr["factor"], lr_min=lr["min_lr"])


@dataclass
class ValidationControl:
    rules: ScheduleRules = field(default_factory=ScheduleRules)
    best_checkpoint_score: float | None = None
    best_episode: int | None = None
    early_stop_reference: float | None = None
    scheduler_reference: float | None = None
    early_bad_validations: int = 0
    scheduler_bad_validations: int = 0
    lr_reductions: int = 0

    def _significant(self, score, reference):
        return reference is None or score <= reference * (1.0 - self.rules.significant_improvement_fraction)

    def observe(self, episode, mean_ttt, valid, optimizers):
        r = self.rules
        if episode < r.validation_interval or episode % r.validation_interval or episode > r.max_episodes:
            raise ValueError(f"Validation episode {episode} is not a multiple of "
                             f"{r.validation_interval} within the {r.max_episodes}-episode cap")
        result = {"save_best": False, "reduce_lr": False, "stop": episode >= r.max_episodes,
                  "valid": bool(valid), "reason": None}
        if not valid or mean_ttt is None or not math.isfinite(mean_ttt):
            result["reason"] = "invalid_validation"
            return result
        score = float(mean_ttt)
        if self.best_checkpoint_score is None or score < self.best_checkpoint_score:
            self.best_checkpoint_score, self.best_episode = score, episode
            result["save_best"] = True
        if self._significant(score, self.early_stop_reference):
            self.early_stop_reference, self.early_bad_validations = score, 0
        else:
            self.early_bad_validations += 1
        if episode >= r.lr_start_episode:
            if self._significant(score, self.scheduler_reference):
                self.scheduler_reference, self.scheduler_bad_validations = score, 0
            else:
                self.scheduler_bad_validations += 1
                if self.scheduler_bad_validations >= r.lr_patience:
                    changed = False
                    for optimizer in optimizers:
                        for group in optimizer.param_groups:
                            old = float(group["lr"])
                            group["lr"] = max(old * r.lr_factor, r.lr_min)
                            changed |= group["lr"] < old
                    result["reduce_lr"] = changed
                    self.lr_reductions += int(changed)
                    self.scheduler_bad_validations = 0
        result["stop"] = result["stop"] or (episode >= r.min_episodes and
                                            self.early_bad_validations >= r.early_stop_patience)
        if result["stop"]:
            result["reason"] = "max_episodes" if episode >= r.max_episodes else "early_stop"
        return result

    def should_skip_resume(self, episode):
        r = self.rules
        return episode >= r.max_episodes or (episode >= r.min_episodes and
                                              self.early_bad_validations >= r.early_stop_patience)

    def state_dict(self):
        state = asdict(self)
        state["rules"] = asdict(self.rules)
        return state

    @classmethod
    def from_state_dict(cls, state, rules=None):
        state = dict(state)
        stored = ScheduleRules(**state.pop("rules"))
        if rules is not None and asdict(rules) != asdict(stored):
            changed = {k: (v, asdict(rules)[k]) for k, v in asdict(stored).items()
                       if asdict(rules)[k] != v}
            # Only extending the hard cap (pilot -> main run) is a protocol-preserving change.
            if set(changed) - {"max_episodes"}:
                raise ValueError(f"Resume would change schedule rules: {changed}")
            stored = rules
        return cls(rules=stored, **state)
