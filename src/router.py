"""Milestone 8: CPU-only multilingual embedding router + deterministic 4-step planner.

Strictly executes on CPU (`device="cpu"`, 0 MB GPU VRAM) using cached
`intfloat/multilingual-e5-small` embeddings (`query: ` prefix) + a multi-label
classifier scoring 5 labels: `fncall`, `summarize`, `rewrite`, `translate`, `general_chat`.

Deterministic planning policy (PRD v4.2):
- If `general_chat` wins (exceeds threshold / dominates task scores) OR no task adapter
  clears its approved confidence threshold -> emit single-step Base-Model Fallback
  (`adapter_name="base"`, `use_base_fallback=True`, signaling `model.disable_adapter()`).
- Otherwise, order all triggered task adapters strictly by fixed logical priority:
  `fncall -> summarize -> rewrite -> translate` (bounded strictly to max 4 steps).
- Supports explicit manual override bypassing auto-routing while emitting the same
  transparent `RouteDecision` and `ExecutionPlan` structures for M9/M10 SSE events.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent

ROUTER_LABELS: tuple[str, ...] = ("fncall", "summarize", "rewrite", "translate", "general_chat")
TASK_PRIORITY_ORDER: tuple[str, ...] = ("fncall", "summarize", "rewrite", "translate")
MAX_PLAN_STEPS: int = 4

DEFAULT_E5_MODEL_ID = "intfloat/multilingual-e5-small"
DEFAULT_E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DEFAULT_E5_SNAPSHOT = (
    ROOT
    / ".hf_cache"
    / "models--intfloat--multilingual-e5-small"
    / "snapshots"
    / DEFAULT_E5_REVISION
)
DEFAULT_ROUTER_CONFIG = ROOT / "configs" / "router.yaml"
DEFAULT_ROUTER_ARTIFACT = ROOT / "adapters" / "router" / "classifier.joblib"


@dataclass(frozen=True)
class PlanStep:
    step_index: int
    task: str  # one of fncall, summarize, rewrite, translate, general_chat
    adapter_name: str  # adapter name or "base" (disable_adapter())
    use_base_fallback: bool
    input_source: str  # "user_prompt" or "step_{k}_output"
    depends_on_step: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RouteDecision:
    prompt: str
    scores: dict[str, float]
    thresholds: dict[str, float]
    active_labels: list[str]
    primary_label: str
    use_base_fallback: bool
    fallback_reason: str | None
    manual_override: list[str] | None
    routing_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutionPlan:
    steps: list[PlanStep] = field(default_factory=list)
    use_base_fallback: bool = False
    max_steps_cap: int = MAX_PLAN_STEPS

    @property
    def step_tasks(self) -> list[str]:
        return [s.adapter_name for s in self.steps]

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [s.to_dict() for s in self.steps],
            "step_tasks": self.step_tasks,
            "use_base_fallback": self.use_base_fallback,
            "max_steps_cap": self.max_steps_cap,
        }


def build_deterministic_plan(
    active_task_labels: list[str],
    use_base_fallback: bool = False,
) -> ExecutionPlan:
    """Order triggered task adapters deterministically (`fncall -> summarize -> rewrite -> translate`, max 4).

    When `use_base_fallback=True` or no valid task adapters are active, returns a
    single-step `base` fallback plan signaling `model.disable_adapter()`.
    """
    ordered_tasks = [t for t in TASK_PRIORITY_ORDER if t in active_task_labels][:MAX_PLAN_STEPS]
    if use_base_fallback or not ordered_tasks:
        return ExecutionPlan(
            steps=[
                PlanStep(
                    step_index=1,
                    task="general_chat",
                    adapter_name="base",
                    use_base_fallback=True,
                    input_source="user_prompt",
                    depends_on_step=None,
                )
            ],
            use_base_fallback=True,
            max_steps_cap=MAX_PLAN_STEPS,
        )

    steps: list[PlanStep] = []
    for idx, task in enumerate(ordered_tasks, start=1):
        steps.append(
            PlanStep(
                step_index=idx,
                task=task,
                adapter_name=task,
                use_base_fallback=False,
                input_source="user_prompt" if idx == 1 else f"step_{idx - 1}_output",
                depends_on_step=None if idx == 1 else idx - 1,
            )
        )
    return ExecutionPlan(steps=steps, use_base_fallback=False, max_steps_cap=MAX_PLAN_STEPS)


class CPUEmbedder:
    """Strictly CPU-only `intfloat/multilingual-e5-small` embedder (`0 MB` GPU VRAM)."""

    def __init__(self, snapshot_dir: Path | str = DEFAULT_E5_SNAPSHOT, max_length: int = 256) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self.snapshot_dir = Path(snapshot_dir)
        self.max_length = max_length
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.snapshot_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(self.snapshot_dir), local_files_only=True)
        self.model.to(self.device)
        self.model.eval()

    def encode_queries(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode prompts on CPU with E5 `query: ` prefix and L2 normalization."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                prefixed = [f"query: {t.strip()}" for t in texts[i : i + batch_size]]
                enc = self.tokenizer(
                    prefixed,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                # Strictly keep all tensors on CPU (0 GPU allocation!)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                normed = F.normalize(pooled, p=2, dim=1)
                chunks.append(normed.numpy().astype(np.float32))
        return np.vstack(chunks)


_META_CHAT_QUESTION_RE = re.compile(
    r"^\s*(?:why|what|how\s+come|did|do|can|could|are)\b.*\b(?:you|your|yourself|that\s+(?:message|reply|response|answer)|same\s+message|previous\s+(?:message|reply|response))\b",
    re.IGNORECASE,
)
_EXPLICIT_TASK_DIRECTIVE_RE = re.compile(
    r"\b(?:re-?write|re-?phrase|polish|proofread|grammar|tone|summarize|summary|recap|tl;dr|"
    r"translate|translation|hindi|telugu|english|remind|reminder|reminders|notes|email|draft|query|list)\b",
    re.IGNORECASE,
)


def _is_conversational_meta_followup(prompt: str) -> bool:
    """Detect direct conversational follow-up questions about the assistant with no task verbs."""
    text = prompt.strip()
    if len(text) > 200 or ":" in text:
        return False
    return bool(_META_CHAT_QUESTION_RE.search(text)) and not bool(_EXPLICIT_TASK_DIRECTIVE_RE.search(text))


def apply_routing_thresholds(
    scores: dict[str, float],
    thresholds: dict[str, float],
    general_chat_margin: float = 0.0,
) -> tuple[list[str], str, bool, str | None]:
    """Convert raw 5-label probabilities into active labels + Base-Model Fallback decision.

    Rules:
    1. Task adapters (`fncall`, `summarize`, `rewrite`, `translate`) trigger if `score >= threshold[label]`.
    2. If `general_chat` clears its threshold AND exceeds `max(task_scores) + general_chat_margin`
       (or no task adapter cleared its threshold), activate Base-Model Fallback (`disable_adapter()`).
    3. Returns `(active_labels, primary_label, use_base_fallback, fallback_reason)`.
    """
    triggered_tasks = [
        t for t in TASK_PRIORITY_ORDER if scores.get(t, 0.0) >= thresholds.get(t, 0.5)
    ]
    gc_score = scores.get("general_chat", 0.0)
    gc_thresh = thresholds.get("general_chat", 0.5)
    max_task_score = max((scores.get(t, 0.0) for t in TASK_PRIORITY_ORDER), default=0.0)

    if not triggered_tasks:
        return (
            ["general_chat"],
            "general_chat",
            True,
            "general_chat_won" if gc_score >= gc_thresh else "no_adapter_cleared_threshold",
        )

    if gc_score >= gc_thresh and gc_score >= (max_task_score + general_chat_margin):
        return (["general_chat"], "general_chat", True, "general_chat_dominant")

    primary = max(triggered_tasks, key=lambda t: scores.get(t, 0.0))
    return (triggered_tasks, primary, False, None)


class CPURouter:
    """Production CPU-only 5-label router + deterministic 4-step planner."""

    def __init__(
        self,
        classifier_bundle: dict[str, Any],
        embedder: CPUEmbedder | None = None,
    ) -> None:
        self.labels: tuple[str, ...] = tuple(classifier_bundle["labels"])
        self.classifier = classifier_bundle["classifier"]
        self.thresholds: dict[str, float] = {k: float(v) for k, v in classifier_bundle["thresholds"].items()}
        self.general_chat_margin: float = float(classifier_bundle.get("general_chat_margin", 0.0))
        self.classifier_type: str = str(classifier_bundle.get("classifier_type", "unknown"))
        raw_snap = classifier_bundle.get("e5_snapshot_dir")
        snap_path = Path(raw_snap) if raw_snap and Path(raw_snap).exists() else DEFAULT_E5_SNAPSHOT
        self.embedder = embedder or CPUEmbedder(snapshot_dir=snap_path)

    @classmethod
    def from_disk(
        cls,
        artifact_path: Path | str = DEFAULT_ROUTER_ARTIFACT,
        config_path: Path | str | None = DEFAULT_ROUTER_CONFIG,
        embedder: CPUEmbedder | None = None,
    ) -> "CPURouter":
        bundle = joblib.load(artifact_path)
        if config_path is not None and Path(config_path).exists():
            import yaml

            cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
            if "thresholds" in cfg:
                bundle["thresholds"] = {k: float(v) for k, v in cfg["thresholds"].items()}
            if "general_chat_margin" in cfg:
                bundle["general_chat_margin"] = float(cfg["general_chat_margin"])
        return cls(classifier_bundle=bundle, embedder=embedder)

    def predict_proba_batch(self, prompts: list[str], batch_size: int = 64) -> np.ndarray:
        embs = self.embedder.encode_queries(prompts, batch_size=batch_size)
        probs = self.classifier.predict_proba(embs)
        if isinstance(probs, list):
            # MultiOutputClassifier returns list of (N, 2) arrays
            probs = np.column_stack([p[:, 1] for p in probs])
        return np.asarray(probs, dtype=np.float32)

    def route(
        self,
        prompt: str,
        manual_override: list[str] | str | None = None,
    ) -> tuple[RouteDecision, ExecutionPlan]:
        """Route one prompt strictly on CPU and return `(RouteDecision, ExecutionPlan)`."""
        t0 = time.perf_counter()
        if manual_override is not None:
            raw_ov = [manual_override] if isinstance(manual_override, str) else list(manual_override)
            valid_tasks = [t for t in TASK_PRIORITY_ORDER if t in raw_ov]
            use_base = ("general_chat" in raw_ov or "base" in raw_ov) and not valid_tasks
            if not valid_tasks and not use_base:
                use_base = True
            scores = {lbl: (1.0 if lbl in (["general_chat"] if use_base else valid_tasks) else 0.0) for lbl in self.labels}
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            active = ["general_chat"] if use_base else valid_tasks
            decision = RouteDecision(
                prompt=prompt,
                scores=scores,
                thresholds=dict(self.thresholds),
                active_labels=active,
                primary_label=active[0],
                use_base_fallback=use_base,
                fallback_reason="manual_override_base" if use_base else None,
                manual_override=raw_ov,
                routing_latency_ms=latency_ms,
            )
            plan = build_deterministic_plan(valid_tasks, use_base_fallback=use_base)
            return decision, plan

        probs = self.predict_proba_batch([prompt], batch_size=1)[0]
        scores = {lbl: round(float(probs[i]), 5) for i, lbl in enumerate(self.labels)}
        active, primary, use_base, fb_reason = apply_routing_thresholds(
            scores=scores,
            thresholds=self.thresholds,
            general_chat_margin=self.general_chat_margin,
        )
        if not use_base and _is_conversational_meta_followup(prompt):
            active, primary, use_base, fb_reason = (
                ["general_chat"],
                "general_chat",
                True,
                "conversational_followup_guard",
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        decision = RouteDecision(
            prompt=prompt,
            scores=scores,
            thresholds=dict(self.thresholds),
            active_labels=active,
            primary_label=primary,
            use_base_fallback=use_base,
            fallback_reason=fb_reason,
            manual_override=None,
            routing_latency_ms=latency_ms,
        )
        plan = build_deterministic_plan(
            active_task_labels=[] if use_base else active,
            use_base_fallback=use_base,
        )
        return decision, plan


def _labels_to_matrix(rows: list[dict[str, Any]], labels: tuple[str, ...] = ROUTER_LABELS) -> np.ndarray:
    mat = np.zeros((len(rows), len(labels)), dtype=np.int32)
    for i, r in enumerate(rows):
        for j, lbl in enumerate(labels):
            if lbl in r["labels"]:
                mat[i, j] = 1
    return mat


def train_and_tune_router_on_val(
    train_path: Path = ROOT / "data" / "router" / "train.jsonl",
    val_path: Path = ROOT / "data" / "router" / "val.jsonl",
    out_dir: Path = ROOT / "runs" / "router_val_tuning",
    seed: int = 42,
) -> dict[str, Any]:
    """Compare CPU classifiers on validation ONLY and tune per-label thresholds (never touches test)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, precision_recall_fscore_support
    from sklearn.multioutput import MultiOutputClassifier
    from sklearn.neural_network import MLPClassifier

    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    gpu_before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    t0 = time.perf_counter()
    embedder = CPUEmbedder()
    X_train = embedder.encode_queries([r["prompt"] for r in train_rows], batch_size=64)
    X_val = embedder.encode_queries([r["prompt"] for r in val_rows], batch_size=64)
    embed_s = round(time.perf_counter() - t0, 2)
    gpu_after = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    assert gpu_before == 0 and gpu_after == 0, f"Router must use 0 GPU VRAM! got {gpu_before}->{gpu_after}"

    Y_train = _labels_to_matrix(train_rows)
    Y_val = _labels_to_matrix(val_rows)

    candidates = {
        "ovr_logreg_a005": MultiOutputClassifier(
            LogisticRegression(alpha=0.05, max_iter=1000, random_state=seed, class_weight="balanced")
        ),
        "ovr_logreg_a010": MultiOutputClassifier(
            LogisticRegression(alpha=0.10, max_iter=1000, random_state=seed, class_weight="balanced")
        ),
        "ovr_logreg_a025": MultiOutputClassifier(
            LogisticRegression(alpha=0.25, max_iter=1000, random_state=seed, class_weight="balanced")
        ),
        "mlp_64_a005": MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            alpha=0.05,
            batch_size=64,
            max_iter=100,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=seed,
        ),
        "mlp_128_64_a005": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=0.05,
            batch_size=64,
            max_iter=100,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=seed,
        ),
        "mlp_128_64_a001": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=0.001,
            batch_size=64,
            max_iter=100,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=seed,
        ),
    }

    comparison: dict[str, Any] = {}
    best_name = ""
    best_val_exact = -1.0
    best_model = None
    best_thresholds: dict[str, float] = {}
    best_margin = 0.0

    for name, clf in candidates.items():
        ft0 = time.perf_counter()
        clf.fit(X_train, Y_train)
        fit_s = round(time.perf_counter() - ft0, 2)
        raw_probs = clf.predict_proba(X_val)
        if isinstance(raw_probs, list):
            P_val = np.column_stack([p[:, 1] for p in raw_probs])
        else:
            P_val = np.asarray(raw_probs, dtype=np.float32)

        # Tune per-label threshold on val ONLY (maximizing per-label F1 over grid 0.25..0.80)
        tuned_th: dict[str, float] = {}
        per_label_val: dict[str, Any] = {}
        grid = [round(x, 2) for x in np.linspace(0.25, 0.80, 23)]
        for j, lbl in enumerate(ROUTER_LABELS):
            best_t, best_f1 = 0.50, -1.0
            for th in grid:
                preds_j = (P_val[:, j] >= th).astype(int)
                f1 = float(f1_score(Y_val[:, j], preds_j, zero_division=0))
                if f1 > best_f1 or (f1 == best_f1 and abs(th - 0.5) < abs(best_t - 0.5)):
                    best_f1, best_t = f1, th
            tuned_th[lbl] = best_t
            p_j, r_j, f1_j, _ = precision_recall_fscore_support(
                Y_val[:, j], (P_val[:, j] >= best_t).astype(int), average="binary", zero_division=0
            )
            per_label_val[lbl] = {
                "threshold": best_t,
                "precision": round(float(p_j), 4),
                "recall": round(float(r_j), 4),
                "f1": round(float(f1_j), 4),
            }

        # Evaluate full routing decision + deterministic plan exact match on val across margin in [0.0, 0.1]
        best_m_exact = -1.0
        chosen_margin = 0.0
        val_macro_f1 = 0.0
        for margin in (0.0, 0.05, 0.10):
            pred_mat = np.zeros_like(Y_val)
            plan_exact = 0
            for i, row in enumerate(val_rows):
                sc = {lbl: float(P_val[i, j]) for j, lbl in enumerate(ROUTER_LABELS)}
                act, _, use_fb, _ = apply_routing_thresholds(sc, tuned_th, general_chat_margin=margin)
                for j, lbl in enumerate(ROUTER_LABELS):
                    if lbl in act:
                        pred_mat[i, j] = 1
                plan = build_deterministic_plan([] if use_fb else act, use_base_fallback=use_fb)
                if plan.step_tasks == row["expected_plan"]:
                    plan_exact += 1
            em = plan_exact / float(len(val_rows))
            mf1 = float(f1_score(Y_val, pred_mat, average="macro", zero_division=0))
            if em > best_m_exact:
                best_m_exact = em
                chosen_margin = margin
                val_macro_f1 = mf1

        comparison[name] = {
            "fit_s": fit_s,
            "val_macro_f1": round(val_macro_f1, 4),
            "val_plan_exact_match_pct": round(100.0 * best_m_exact, 2),
            "general_chat_margin": chosen_margin,
            "per_label_val": per_label_val,
        }
        if best_m_exact > best_val_exact:
            best_val_exact = best_m_exact
            best_name = name
            best_model = clf
            best_thresholds = tuned_th
            best_margin = chosen_margin

    # Save candidate artifact to runs/router_val_tuning/ (NOT locking configs/router.yaml until approved!)
    cand_bundle = {
        "labels": list(ROUTER_LABELS),
        "classifier_type": best_name,
        "classifier": best_model,
        "thresholds": best_thresholds,
        "general_chat_margin": best_margin,
        "e5_model_id": DEFAULT_E5_MODEL_ID,
        "e5_revision": DEFAULT_E5_REVISION,
        "e5_snapshot_dir": str(DEFAULT_E5_SNAPSHOT),
        "seed": seed,
    }
    joblib.dump(cand_bundle, out_dir / "candidate_classifier.joblib")

    report = {
        "e5_model_id": DEFAULT_E5_MODEL_ID,
        "e5_revision": DEFAULT_E5_REVISION,
        "device": "cpu",
        "gpu_vram_allocated_bytes_before": gpu_before,
        "gpu_vram_allocated_bytes_after": gpu_after,
        "embed_runtime_s": embed_s,
        "train_n": len(train_rows),
        "val_n": len(val_rows),
        "recommended_classifier": best_name,
        "recommended_thresholds": best_thresholds,
        "recommended_general_chat_margin": best_margin,
        "candidates": comparison,
    }
    (out_dir / "val_tuning_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
