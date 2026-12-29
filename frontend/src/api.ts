import type {
  ConfirmActionResponse,
  CreateRequestPayload,
  HealthResponse,
  PipelineEvent,
  PipelineEventType,
  RequestAcceptedResponse,
} from "./types";

const VALID_EVENT_TYPES = new Set<PipelineEventType>([
  "input",
  "route",
  "plan",
  "step_start",
  "generate",
  "validate",
  "tool_call",
  "clarify",
  "final",
]);

export const API_BASE: string =
  (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, "") ?? "";

export function parseSseEventData(raw: string): PipelineEvent | null {
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return null;
    const obj = parsed as Record<string, unknown>;
    if (
      typeof obj.type !== "string" ||
      !VALID_EVENT_TYPES.has(obj.type as PipelineEventType) ||
      typeof obj.ts !== "number" ||
      typeof obj.request_id !== "string" ||
      (obj.step !== null && typeof obj.step !== "number") ||
      !obj.data ||
      typeof obj.data !== "object"
    ) {
      return null;
    }
    return {
      type: obj.type as PipelineEventType,
      ts: obj.ts,
      request_id: obj.request_id,
      step: obj.step as number | null,
      data: obj.data as Record<string, unknown>,
    };
  } catch {
    return null;
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) {
    throw new Error(`Health check failed (HTTP ${res.status})`);
  }
  return (await res.json()) as HealthResponse;
}

export async function createRequest(
  payload: CreateRequestPayload
): Promise<RequestAcceptedResponse> {
  const res = await fetch(`${API_BASE}/api/requests`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      // keep status fallback
    }
    throw new Error(`Failed to submit request: ${detail}`);
  }
  return (await res.json()) as RequestAcceptedResponse;
}

export async function confirmRequest(
  requestId: string,
  approved: boolean
): Promise<ConfirmActionResponse> {
  const res = await fetch(`${API_BASE}/api/requests/${encodeURIComponent(requestId)}/confirm`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ approved }),
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // keep status fallback
    }
    throw new Error(`Confirmation failed: ${detail}`);
  }
  return (await res.json()) as ConfirmActionResponse;
}

export interface SseSubscriptionHandlers {
  onEvent: (event: PipelineEvent) => void;
  onError: (message: string) => void;
  onClose?: () => void;
}

export function subscribeRequestEvents(
  requestId: string,
  handlers: SseSubscriptionHandlers
): () => void {
  const url = `${API_BASE}/api/requests/${encodeURIComponent(requestId)}/events`;
  const es = new EventSource(url);
  let closedCleanly = false;

  const close = () => {
    closedCleanly = true;
    es.close();
    handlers.onClose?.();
  };

  es.onmessage = (msg: MessageEvent<string>) => {
    const parsed = parseSseEventData(msg.data);
    if (!parsed) return;
    handlers.onEvent(parsed);
    if (parsed.type === "final") {
      close();
    }
  };

  es.onerror = () => {
    if (closedCleanly) return;
    es.close();
    handlers.onError("Lost real-time SSE connection to the local FastAPI backend.");
  };

  return close;
}
