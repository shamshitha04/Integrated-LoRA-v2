import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { RotateCcw } from "lucide-react";
import {
  ADAPTER_META,
  type AdapterName,
  type HealthResponse,
  type PipelineTrace,
  type RouterLabel,
} from "../types";

export const DRUM_ORDER: readonly AdapterName[] = [
  "fncall",
  "summarize",
  "rewrite",
  "translate",
  "base",
];

const STEP_ANGLE_DEG = 20;
const DRUM_RADIUS_PX = 148;
const DWELL_MS = 380;
const STEP_NUMERALS = ["①", "②", "③", "④"];

const SUBLINE_DEFAULT: Record<AdapterName, string> = {
  fncall: "r16 · bf16 · native tool_call",
  summarize: "r16 · bf16 · v2.1 sft",
  rewrite: "r16 · bf16 · v2.2 grpo",
  translate: "r16 · bf16 · en / hi / te",
  base: "frozen 0.8b · disable_adapter",
};

const LABEL_FOR_ADAPTER: Record<AdapterName, RouterLabel> = {
  fncall: "fncall",
  summarize: "summarize",
  rewrite: "rewrite",
  translate: "translate",
  base: "general_chat",
};

interface AdapterDrumPickerProps {
  health: HealthResponse | null;
  trace: PipelineTrace | null;
  pinnedAdapter: AdapterName | null;
  onPinAdapter: (adapter: AdapterName | null) => void;
}

export const AdapterDrumPicker: React.FC<AdapterDrumPickerProps> = ({
  health,
  trace,
  pinnedAdapter,
  onPinAdapter,
}) => {
  const [liveIndex, setLiveIndex] = useState<number>(4); // default centered on `base`
  const [isReplaying, setIsReplaying] = useState(false);
  const [dragAngleOffset, setDragAngleOffset] = useState<number | null>(null);
  const [transitionDurationMs, setTransitionDurationMs] = useState<number>(300);

  const prevIndexRef = useRef<number>(4);
  const queueRef = useRef<number[]>([]);
  const drainTimerRef = useRef<number | null>(null);
  const lastQueuedStepKeyRef = useRef<string>("");
  const wheelAccumRef = useRef<number>(0);
  const dragStateRef = useRef<{ startY: number; startAngle: number; moved: boolean } | null>(null);

  const enqueueTargetIndex = useCallback((idx: number, immediate = false) => {
    if (immediate) {
      queueRef.current = [];
      if (drainTimerRef.current !== null) {
        window.clearTimeout(drainTimerRef.current);
        drainTimerRef.current = null;
      }
      const delta = Math.abs(idx - prevIndexRef.current);
      setTransitionDurationMs(Math.min(240 + 90 * delta, 620));
      prevIndexRef.current = idx;
      setLiveIndex(idx);
      return;
    }

    const last =
      queueRef.current.length > 0
        ? queueRef.current[queueRef.current.length - 1]
        : prevIndexRef.current;
    if (last === idx) return;

    queueRef.current.push(idx);

    const stepNext = () => {
      if (queueRef.current.length === 0) {
        drainTimerRef.current = null;
        setIsReplaying(false);
        return;
      }
      const next = queueRef.current.shift()!;
      const delta = Math.abs(next - prevIndexRef.current);
      const dur = Math.min(240 + 90 * delta, 620);
      setTransitionDurationMs(dur);
      prevIndexRef.current = next;
      setLiveIndex(next);
      drainTimerRef.current = window.setTimeout(stepNext, Math.max(DWELL_MS, dur));
    };

    if (drainTimerRef.current === null) {
      stepNext();
    }
  }, []);

  useEffect(() => {
    return () => {
      if (drainTimerRef.current !== null) {
        window.clearTimeout(drainTimerRef.current);
      }
    };
  }, []);

  // Reset queue when switching to a different trace
  useEffect(() => {
    lastQueuedStepKeyRef.current = "";
    queueRef.current = [];
    if (drainTimerRef.current !== null) {
      window.clearTimeout(drainTimerRef.current);
      drainTimerRef.current = null;
    }
    setIsReplaying(false);
  }, [trace?.requestId]);

  // Live-sync drum to genuine SSE events (route -> plan -> step_start -> generate)
  useEffect(() => {
    if (!trace || pinnedAdapter !== null || isReplaying) return;

    const runningStep = trace.steps.find(
      (s) => s.status === "running" || s.status === "awaiting_confirmation"
    );
    const completedSteps = trace.steps.filter((s) => s.status === "completed");
    const targetStep = runningStep ?? completedSteps[completedSteps.length - 1] ?? trace.steps[0];

    let targetName: AdapterName | null = null;
    let key = "";

    if (targetStep) {
      targetName = targetStep.adapterName;
      key = `${trace.requestId}:step:${targetStep.stepIndex}:${targetStep.adapterName}:${targetStep.status}`;
    } else if (trace.router) {
      targetName = trace.router.useBaseFallback
        ? "base"
        : (DRUM_ORDER.find((a) => a === trace.router?.primaryLabel) ?? "base");
      key = `${trace.requestId}:route:${targetName}`;
    }

    if (targetName && key !== lastQueuedStepKeyRef.current) {
      lastQueuedStepKeyRef.current = key;
      const idx = DRUM_ORDER.indexOf(targetName);
      if (idx >= 0) {
        enqueueTargetIndex(idx, false);
      }
    }
  }, [trace, pinnedAdapter, isReplaying, enqueueTargetIndex]);

  const activeIndex =
    pinnedAdapter !== null ? Math.max(0, DRUM_ORDER.indexOf(pinnedAdapter)) : liveIndex;
  const activeAdapter = DRUM_ORDER[activeIndex] ?? "base";
  const activeMeta = ADAPTER_META[activeAdapter];

  const baseAngleDeg = activeIndex * STEP_ANGLE_DEG;
  const drumAngleDeg = dragAngleOffset !== null ? dragAngleOffset : baseAngleDeg;

  const planMetaByAdapter = useMemo(() => {
    const map = new Map<
      AdapterName,
      {
        stepIndex: number;
        status: string;
        tokens: number | null;
        latencyMs: number | null;
        switchMs: number | null;
        direction?: string;
      }
    >();
    if (!trace) return map;
    for (const s of trace.steps) {
      map.set(s.adapterName, {
        stepIndex: s.stepIndex,
        status: s.status,
        tokens: s.tokens,
        latencyMs: s.latencyMs,
        switchMs: s.adapterSwitchMs,
        direction: s.direction,
      });
    }
    return map;
  }, [trace]);

  const activeStepData = planMetaByAdapter.get(activeAdapter);

  const lensSubline = useMemo(() => {
    if (activeAdapter === "base") {
      if (activeStepData?.tokens !== null && activeStepData?.tokens !== undefined) {
        return `disable_adapter · 0.0 ms · ${activeStepData.tokens} tok`;
      }
      return SUBLINE_DEFAULT.base;
    }
    if (activeStepData) {
      const parts = ["r16 · bf16"];
      if (activeStepData.direction) parts.push(activeStepData.direction);
      if (activeStepData.switchMs !== null && activeStepData.switchMs > 0) {
        parts.push(`${activeStepData.switchMs.toFixed(1)} ms swap`);
      }
      if (activeStepData.tokens !== null) {
        parts.push(`${activeStepData.tokens} tok`);
      } else if (activeStepData.status === "running") {
        parts.push("generating…");
      } else if (activeStepData.status === "awaiting_confirmation") {
        parts.push("awaiting approval");
      }
      return parts.join(" · ");
    }
    const routerScore = trace?.router?.scores[LABEL_FOR_ADAPTER[activeAdapter]];
    if (routerScore !== undefined) {
      return `${SUBLINE_DEFAULT[activeAdapter]} · ${(routerScore * 100).toFixed(0)}%`;
    }
    return SUBLINE_DEFAULT[activeAdapter];
  }, [activeAdapter, activeStepData, trace?.router]);

  const selectIndexByUser = useCallback(
    (idx: number) => {
      const clamped = Math.max(0, Math.min(DRUM_ORDER.length - 1, idx));
      const delta = Math.abs(clamped - prevIndexRef.current);
      setTransitionDurationMs(Math.min(240 + 90 * delta, 620));
      prevIndexRef.current = clamped;
      setLiveIndex(clamped);
      setIsReplaying(false);
      onPinAdapter(DRUM_ORDER[clamped]);
    },
    [onPinAdapter]
  );

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      selectIndexByUser(activeIndex + 1);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      selectIndexByUser(activeIndex - 1);
    } else if (e.key === "Home") {
      e.preventDefault();
      selectIndexByUser(0);
    } else if (e.key === "End") {
      e.preventDefault();
      selectIndexByUser(DRUM_ORDER.length - 1);
    } else if (e.key === "Enter") {
      e.preventDefault();
      onPinAdapter(activeAdapter);
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    wheelAccumRef.current += e.deltaY;
    if (Math.abs(wheelAccumRef.current) >= 40) {
      const dir = wheelAccumRef.current > 0 ? 1 : -1;
      wheelAccumRef.current = 0;
      selectIndexByUser(activeIndex + dir);
    }
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest("button")) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragStateRef.current = {
      startY: e.clientY,
      startAngle: baseAngleDeg,
      moved: false,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const st = dragStateRef.current;
    if (!st) return;
    const dy = e.clientY - st.startY;
    if (Math.abs(dy) > 3) st.moved = true;
    const deltaDeg = ((-dy / DRUM_RADIUS_PX) * 180) / Math.PI;
    const minDeg = -STEP_ANGLE_DEG * 0.4;
    const maxDeg = (DRUM_ORDER.length - 1) * STEP_ANGLE_DEG + STEP_ANGLE_DEG * 0.4;
    setDragAngleOffset(Math.max(minDeg, Math.min(maxDeg, st.startAngle + deltaDeg)));
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const st = dragStateRef.current;
    if (!st) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    const finalAngle = dragAngleOffset;
    dragStateRef.current = null;
    setDragAngleOffset(null);
    if (st.moved && finalAngle !== null) {
      const snapped = Math.round(finalAngle / STEP_ANGLE_DEG);
      selectIndexByUser(snapped);
    }
  };

  const handleReplay = () => {
    if (!trace || trace.steps.length === 0) return;
    onPinAdapter(null);
    queueRef.current = [];
    if (drainTimerRef.current !== null) {
      window.clearTimeout(drainTimerRef.current);
      drainTimerRef.current = null;
    }
    setIsReplaying(true);
    const indices = trace.steps
      .map((s) => DRUM_ORDER.indexOf(s.adapterName))
      .filter((i) => i >= 0);
    if (indices.length === 0) {
      setIsReplaying(false);
      return;
    }
    // Start cleanly from first step, then ratchet sequentially with dwell
    enqueueTargetIndex(indices[0], true);
    if (indices.length === 1) {
      drainTimerRef.current = window.setTimeout(() => setIsReplaying(false), DWELL_MS);
      return;
    }
    let cursor = 1;
    const advance = () => {
      if (cursor >= indices.length) {
        drainTimerRef.current = null;
        setIsReplaying(false);
        return;
      }
      const next = indices[cursor++];
      const delta = Math.abs(next - prevIndexRef.current);
      const dur = Math.min(240 + 90 * delta, 620);
      setTransitionDurationMs(dur);
      prevIndexRef.current = next;
      setLiveIndex(next);
      drainTimerRef.current = window.setTimeout(advance, Math.max(DWELL_MS + 180, dur));
    };
    drainTimerRef.current = window.setTimeout(advance, DWELL_MS + 180);
  };

  const plannedSteps = trace?.steps ?? [];
  const backendShort = health?.serving_backend ?? "hf_peft_bf16";

  // 17 tick marks spanning -80deg..+80deg in 10deg increments (major every 20deg)
  const ticks = useMemo(() => Array.from({ length: 17 }, (_, i) => (i - 8) * 10), []);

  return (
    <section
      className="drum-section"
      aria-label="3D Adapter Drum Picker"
      data-testid="adapter-drum-picker"
      style={{ ["--active-accent" as string]: activeMeta.color }}
    >
      <div className="drum-bar">
        <div className="drum-bar-left">
          <span className="mono-label">ADAPTER DRUM</span>
          <span className="drum-mode-indicator">
            <span
              className="status-dot-sm"
              style={{
                backgroundColor: pinnedAdapter !== null ? activeMeta.color : "var(--fg-3)",
              }}
            />
            {pinnedAdapter !== null ? "PINNED" : isReplaying ? "REPLAY" : "LIVE"}
          </span>
        </div>

        <div className="drum-bar-actions">
          {pinnedAdapter !== null && (
            <button
              type="button"
              className="text-btn"
              onClick={() => onPinAdapter(null)}
            >
              Follow live
            </button>
          )}
          {plannedSteps.length > 0 && (
            <button
              type="button"
              className="text-btn icon-inline"
              onClick={handleReplay}
              title="Replay adapter switches"
            >
              <RotateCcw size={11} aria-hidden="true" />
              <span>Replay</span>
            </button>
          )}
        </div>
      </div>

      {/* Outer viewport clips cleanly; inner drum holds preserve-3d */}
      <div
        className="drum-viewport"
        role="listbox"
        tabIndex={0}
        aria-label="Select active LoRA adapter"
        aria-activedescendant={`drum-face-${activeAdapter}`}
        onKeyDown={handleKeyDown}
        onWheel={handleWheel}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
      >
        {/* Center Lens Frame */}
        <div className="drum-lens" aria-hidden="true">
          <span className="drum-lens-notch" style={{ backgroundColor: activeMeta.color }} />
        </div>

        {/* Left Gutter Multi-Step Chain Spine */}
        {plannedSteps.length > 1 && (
          <div className="drum-chain-spine" aria-hidden="true">
            {plannedSteps.map((s, idx) => (
              <span
                key={`${s.stepIndex}-${idx}`}
                className="chain-spine-seg"
                style={{
                  backgroundColor:
                    s.status === "completed" || s.status === "running"
                      ? ADAPTER_META[s.adapterName].color
                      : "var(--fg-4)",
                }}
              />
            ))}
          </div>
        )}

        {/* Right Edge Precision Detent Ruler */}
        <div className="drum-detents" aria-hidden="true">
          {ticks.map((deg) => {
            const isMajor = deg % 20 === 0;
            const isCenter = deg === 0;
            return (
              <span
                key={deg}
                className={`detent-tick ${isMajor ? "major" : "minor"} ${
                  isCenter ? "center" : ""
                }`}
              />
            );
          })}
        </div>

        {/* 3D Open-Arc Drum */}
        <div
          className={`drum-cylinder ${dragAngleOffset !== null ? "dragging" : ""}`}
          style={{
            transform: `translateZ(-${DRUM_RADIUS_PX}px) rotateX(${drumAngleDeg.toFixed(2)}deg)`,
            transitionDuration: dragAngleOffset !== null ? "0ms" : `${transitionDurationMs}ms`,
          }}
        >
          {DRUM_ORDER.map((name, idx) => {
            const meta = ADAPTER_META[name];
            const faceAngle = -idx * STEP_ANGLE_DEG;
            const relAngle = drumAngleDeg + faceAngle;
            const absRel = Math.abs(relAngle);
            const isActive = idx === activeIndex;
            const opacity =
              absRel >= 70 ? 0 : Math.max(0.18, Math.cos((relAngle * Math.PI) / 180));
            const planInfo = planMetaByAdapter.get(name);
            const numeral =
              planInfo && planInfo.stepIndex >= 1 && planInfo.stepIndex <= 4
                ? STEP_NUMERALS[planInfo.stepIndex - 1]
                : null;
            const score = trace?.router?.scores[LABEL_FOR_ADAPTER[name]];

            return (
              <button
                key={name}
                id={`drum-face-${name}`}
                type="button"
                role="option"
                aria-selected={isActive}
                data-testid={`drum-face-${name}`}
                data-active={isActive ? "true" : "false"}
                className={`drum-face ${isActive ? "active" : ""}`}
                style={{
                  transform: `rotateX(${faceAngle}deg) translateZ(${DRUM_RADIUS_PX}px)`,
                  opacity: isActive ? 1 : Number(opacity.toFixed(3)),
                }}
                onClick={() => selectIndexByUser(idx)}
              >
                <div className="drum-face-main">
                  <span
                    className="status-dot-sm"
                    style={{ backgroundColor: meta.color }}
                  />
                  <span className="drum-face-title">{meta.label}</span>
                  {numeral && (
                    <span
                      className="drum-step-numeral"
                      style={{
                        color:
                          planInfo?.status === "completed" || planInfo?.status === "running"
                            ? meta.color
                            : "var(--fg-3)",
                      }}
                    >
                      {numeral}
                    </span>
                  )}
                </div>
                <div className="drum-face-sub">
                  {isActive ? (
                    <span>{lensSubline}</span>
                  ) : (
                    <span>
                      {name}
                      {score !== undefined ? ` · ${(score * 100).toFixed(0)}%` : ""}
                    </span>
                  )}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Quiet Footnote Strip */}
      <div className="drum-foot">
        <span className="drum-foot-mono">
          {backendShort} · scroll / drag / ↑↓ to pin
        </span>
        {plannedSteps.length > 0 && (
          <span className="drum-foot-chain">
            {plannedSteps.map((s) => s.adapterName).join(" → ")}
          </span>
        )}
      </div>
    </section>
  );
};
