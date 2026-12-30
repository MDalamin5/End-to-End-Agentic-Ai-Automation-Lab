import type {
  Activity,
  ActivityCreateInput,
  ActivityUpdateInput,
  AuditLogItem,
  CompanionBriefing,
  Company,
  CompanyCreateInput,
  Contact,
  ContactCreateInput,
  CrmSnapshot,
  Deal,
  Deal360,
  DealCreateInput,
  DealUpdateInput,
  EmailDraft,
  EmailDraftCreateInput,
  HealthResponse,
  PendingApprovalItem,
  ThreadStateResponse,
  ThreadSummary,
  Ticket,
  TicketCreateInput,
  TicketUpdateInput,
  UserRole,
  WorkspaceFileEntry,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") ?? "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => res.statusText);
    throw new Error(`HTTP ${res.status}: ${detail}`);
  }
  return (await res.json()) as T;
}

export interface SseCallbacks {
  onEvent: (event: string, data: Record<string, unknown>) => void;
  onError?: (err: Error) => void;
}

async function consumeSseResponse(res: Response, callbacks: SseCallbacks): Promise<void> {
  if (!res.ok || !res.body) {
    const detail = await res.text().catch(() => res.statusText);
    throw new Error(`SSE HTTP ${res.status}: ${detail}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";

    for (const block of blocks) {
      if (!block.trim()) continue;
      let eventName = "message";
      const dataLines: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (dataLines.length > 0) {
        try {
          const parsed = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
          callbacks.onEvent(eventName, parsed);
        } catch {
          // Ignore malformed chunk
        }
      }
    }
  }
}

export const api = {
  getHealth: () => requestJson<HealthResponse>("/health"),
  getSnapshot: () => requestJson<CrmSnapshot>("/api/v1/crm/snapshot"),
  getBriefing: () => requestJson<CompanionBriefing>("/api/v1/companion/briefing"),
  refreshBriefing: () =>
    requestJson<CompanionBriefing>("/api/v1/companion/refresh", { method: "POST" }),
  acceptAction: (actionId: number) =>
    requestJson<{ recommendation: unknown; created_activity: Activity }>(
      `/api/v1/companion/actions/${actionId}/accept`,
      { method: "POST" }
    ),
  snoozeAction: (actionId: number, horizon: "today" | "tomorrow" = "tomorrow") =>
    requestJson<unknown>(`/api/v1/companion/actions/${actionId}/snooze`, {
      method: "POST",
      body: JSON.stringify({ horizon }),
    }),
  dismissAction: (actionId: number) =>
    requestJson<unknown>(`/api/v1/companion/actions/${actionId}/dismiss`, { method: "POST" }),
  getPendingApprovals: () => requestJson<PendingApprovalItem[]>("/api/v1/approvals/pending"),

  getCompanies: () => requestJson<Company[]>("/api/v1/companies"),
  createCompany: (payload: CompanyCreateInput) =>
    requestJson<Company>("/api/v1/companies", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getContacts: () => requestJson<Contact[]>("/api/v1/contacts?limit=100"),
  createContact: (payload: ContactCreateInput) =>
    requestJson<Contact>("/api/v1/contacts", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getDeals: (staleOnly = false) =>
    requestJson<Deal[]>(`/api/v1/deals${staleOnly ? "?stale_only=true" : ""}`),
  getDeal360: (dealId: number) => requestJson<Deal360>(`/api/v1/deals/${dealId}`),
  createDeal: (payload: DealCreateInput) =>
    requestJson<Deal>("/api/v1/deals", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateDeal: (dealId: number, payload: DealUpdateInput) =>
    requestJson<Deal>(`/api/v1/deals/${dealId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  getActivities: () => requestJson<Activity[]>("/api/v1/activities?limit=100"),
  createActivity: (payload: ActivityCreateInput) =>
    requestJson<Activity>("/api/v1/activities", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateActivity: (activityId: number, payload: ActivityUpdateInput) =>
    requestJson<Activity>(`/api/v1/activities/${activityId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  deleteActivity: (activityId: number) =>
    requestJson<{ deleted: boolean; id: number }>(`/api/v1/activities/${activityId}`, {
      method: "DELETE",
    }),
  completeActivity: (activityId: number, outcome?: string) =>
    requestJson<Activity>(`/api/v1/activities/${activityId}/complete`, {
      method: "PATCH",
      body: JSON.stringify({ outcome: outcome ?? "Completed from Companion CRM UI" }),
    }),
  getTickets: () => requestJson<Ticket[]>("/api/v1/tickets"),
  createTicket: (payload: TicketCreateInput) =>
    requestJson<Ticket>("/api/v1/tickets", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateTicket: (ticketId: number, payload: TicketUpdateInput) =>
    requestJson<Ticket>(`/api/v1/tickets/${ticketId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  getEmailDrafts: () => requestJson<EmailDraft[]>("/api/v1/email-drafts"),
  createEmailDraft: (payload: EmailDraftCreateInput) =>
    requestJson<EmailDraft>("/api/v1/email-drafts", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getThreads: () => requestJson<ThreadSummary[]>("/api/v1/threads"),
  getThreadState: (threadId: string) =>
    requestJson<ThreadStateResponse>(`/api/v1/threads/${encodeURIComponent(threadId)}/state`),
  getAuditLogs: () =>
    requestJson<{ total: number; items: AuditLogItem[] }>("/api/v1/audit-logs?limit=100"),
  getWorkspaceFiles: () =>
    requestJson<{ root: string; files: WorkspaceFileEntry[] }>("/api/v1/workspace/files"),
  readWorkspaceFile: (path: string) =>
    requestJson<{ path: string; virtual_path: string; content: string }>(
      `/api/v1/workspace/files/${encodeURI(path)}`
    ),
  uploadWorkspaceFile: (payload: { folder: string; filename: string; content_base64: string }) =>
    requestJson<WorkspaceFileEntry>("/api/v1/workspace/upload", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  streamChat: async (
    payload: { thread_id: string; message: string; user_role: UserRole },
    callbacks: SseCallbacks
  ): Promise<void> => {
    try {
      const res = await fetch(`${API_BASE}/api/v1/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      await consumeSseResponse(res, callbacks);
    } catch (err) {
      callbacks.onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  },

  resumeThread: async (
    threadId: string,
    payload: {
      decision: "approve" | "edit" | "reject";
      edited_args?: Record<string, unknown>;
      feedback?: string;
      user_role: UserRole;
    },
    callbacks: SseCallbacks
  ): Promise<void> => {
    try {
      const res = await fetch(`${API_BASE}/api/v1/threads/${encodeURIComponent(threadId)}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      await consumeSseResponse(res, callbacks);
    } catch (err) {
      callbacks.onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  },
};
