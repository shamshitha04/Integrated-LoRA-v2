export type AdapterName = "fncall" | "summarize" | "rewrite" | "translate" | "base";

export type ManualAdapterChoice =
  | "fncall"
  | "summarize"
  | "rewrite"
  | "translate"
  | "general_chat";

export type ToneChoice =
  | "professional"
  | "friendly"
  | "polite"
  | "assertive"
  | "casual";

export type LangCode = "EN" | "HI" | "TE";

export type RouterLabel =
  | "fncall"
  | "summarize"
  | "rewrite"
  | "translate"
  | "general_chat";

export type PipelineEventType =
  | "input"
  | "route"
  | "plan"
  | "step_start"
  | "generate"
  | "validate"
  | "tool_call"
  | "clarify"
  | "final";

export interface PipelineEvent {
  type: PipelineEventType;
  ts: number;
  request_id: string;
  step: number | null;
  data: Record<string, unknown>;
}

export interface AdapterBadgeMeta {
  name: AdapterName;
  label: string;
  color: string;
}

export const ADAPTER_META: Record<AdapterName, AdapterBadgeMeta> = {
  fncall: { name: "fncall", label: "Function Calling", color: "#E5484D" },
  summarize: { name: "summarize", label: "Summarization", color: "#30A46C" },
  rewrite: { name: "rewrite", label: "Rewrite & Tone", color: "#F5A524" },
  translate: { name: "translate", label: "Translation", color: "#8E4EC6" },
  base: { name: "base", label: "Base / General Chat", color: "#6B7280" },
};

export const ROUTER_LABEL_COLORS: Record<RouterLabel, string> = {
  fncall: "#E5484D",
  summarize: "#30A46C",
  rewrite: "#F5A524",
  translate: "#8E4EC6",
  general_chat: "#6B7280",
};

export const ROUTER_LABELS_ORDER: readonly RouterLabel[] = [
  "fncall",
  "summarize",
  "rewrite",
  "translate",
  "general_chat",
];

export interface VramSnapshot {
  allocated_mb: number;
  reserved_mb: number;
  max_allocated_mb: number;
  max_reserved_mb: number;
}

export interface HealthResponse {
  status: string;
  base_model_id: string;
  base_revision: string;
  serving_backend: string;
  router_device: string;
  loaded_adapters: string[];
  adapters: AdapterBadgeMeta[];
  queue_depth: number;
  active_jobs: number;
  pending_confirmations: number;
  vram_mb: VramSnapshot;
}

export interface ChatHistoryTurn {
  role: "user" | "assistant";
  content: string;
}

export interface CreateRequestPayload {
  prompt: string;
  manual_adapter?: ManualAdapterChoice | ManualAdapterChoice[] | null;
  tone?: ToneChoice | null;
  source_language?: LangCode | null;
  target_language?: LangCode | null;
  translation_direction?: string | null;
  pivot_mode?: boolean;
  history?: ChatHistoryTurn[];
}

export interface RequestAcceptedResponse {
  request_id: string;
  status: string;
}

export interface ConfirmActionResponse {
  request_id: string;
  status: string;
  approved: boolean;
}

export type StepStatus =
  | "queued"
  | "running"
  | "awaiting_confirmation"
  | "completed"
  | "cancelled"
  | "error";

export interface StepTrace {
  stepIndex: number;
  task: string;
  adapterName: AdapterName;
  status: StepStatus;
  inputSource: string;
  latencyMs: number | null;
  tokens: number | null;
  vramMb: number | null;
  vramPeakMb: number | null;
  adapterSwitchMs: number | null;
  direction?: string;
  pivotHop?: number;
  instruction?: string;
  outputPreview?: string;
}

export interface ValidationTrace {
  step: number | null;
  attempt: number;
  retries: number;
  ok: boolean;
  action: string | null;
  toolName: string | null;
  errors: string[];
}

export interface ToolCallTrace {
  step: number | null;
  toolName: string;
  arguments: Record<string, unknown>;
  requiresConfirmation: boolean;
  status: "awaiting_confirmation" | "executed" | "cancelled";
  confirmed?: boolean;
  result?: Record<string, unknown>;
}

export interface PendingApproval {
  requestId: string;
  toolName: string;
  arguments: Record<string, unknown>;
  question: string;
  decision: "pending" | "submitting" | "approved" | "cancelled";
}

export interface RouterTrace {
  scores: Record<RouterLabel, number>;
  thresholds: Record<RouterLabel, number>;
  activeLabels: string[];
  primaryLabel: string;
  useBaseFallback: boolean;
  fallbackReason: string | null;
  manualOverride: string[] | null;
  routingLatencyMs: number;
}

export interface PipelineTrace {
  requestId: string;
  prompt: string;
  status:
    | "queued"
    | "running"
    | "awaiting_confirmation"
    | "completed"
    | "clarification_needed"
    | "cancelled"
    | "failed";
  router: RouterTrace | null;
  steps: StepTrace[];
  validations: ValidationTrace[];
  toolCalls: ToolCallTrace[];
  clarification: string | null;
  pendingApproval: PendingApproval | null;
  adapterBadges: AdapterBadgeMeta[];
  usedBaseFallback: boolean;
  fncallRetriesUsed: number;
  totalLatencyMs: number | null;
  vramPeakMb: number | null;
  output: string;
  error: string | null;
  events: PipelineEvent[];
}
