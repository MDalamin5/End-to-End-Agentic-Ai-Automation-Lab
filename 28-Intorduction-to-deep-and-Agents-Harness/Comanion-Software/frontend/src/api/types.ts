export type UserRole = "manager" | "sales_rep";

export type NavTab =
  | "command"
  | "deals"
  | "companies"
  | "contacts"
  | "activities"
  | "tickets"
  | "drafts"
  | "workspace"
  | "audit";

export interface HealthResponse {
  status: string;
  app: string;
  database: string;
  default_model: string;
  reasoning_model: string;
}

export interface CrmSnapshot {
  companies_count: number;
  contacts_count: number;
  open_deals_count: number;
  open_pipeline_value: number;
  weighted_pipeline_value: number;
  retainer_mrr: number;
  stale_deals_count: number;
  urgent_tickets_count: number;
  pending_drafts_count: number;
  pending_approvals_count: number;
}

export interface Activity {
  id: number;
  entity_type: string;
  entity_id: number;
  activity_type: string;
  summary: string;
  outcome: string | null;
  status: "planned" | "pending_review" | "completed" | "missed";
  due_at: string | null;
  completed_at: string | null;
  created_by: string;
  created_at: string | null;
}

export interface ActionRecommendation {
  id: number;
  entity_type: string;
  entity_id: number;
  horizon: "now" | "today" | "tomorrow";
  priority: "critical" | "high" | "medium";
  action_type: string;
  title: string;
  rationale: string;
  coaching_notes: string;
  recommended_offer: string;
  proposed_payload: Record<string, unknown>;
  status: "pending" | "accepted" | "snoozed" | "dismissed";
  created_at: string | null;
}

export interface CompanionBriefing {
  completed_today: Activity[];
  completed_today_count: number;
  missed_overdue: Activity[];
  missed_overdue_count: number;
  do_now: ActionRecommendation | null;
  today_queue: ActionRecommendation[];
  tomorrow_plan: ActionRecommendation[];
  stale_deals_count: number;
  urgent_tickets_count: number;
  newly_created_count?: number;
}

export interface Company {
  id: number;
  name: string;
  domain: string;
  industry: string;
  employee_count: number;
  arr: number;
  tier: "smb" | "mid" | "enterprise";
  health_score: number;
  created_at: string | null;
}

export interface Contact {
  id: number;
  company_id: number;
  company_name: string | null;
  full_name: string;
  email: string;
  phone: string | null;
  job_title: string;
  lead_score: number;
  lead_status: "new" | "qualified" | "nurturing" | "disqualified";
  created_at: string | null;
}

export interface Deal {
  id: number;
  company_id: number;
  company_name: string | null;
  contact_id: number;
  contact_name: string | null;
  title: string;
  deal_type: "project" | "retainer" | "discovery_sprint";
  amount: number;
  stage: "inbound" | "discovery" | "proposal_sent" | "negotiation" | "closed_won" | "closed_lost";
  probability: number;
  owner: string;
  proposal_sent_at: string | null;
  expected_close_date: string | null;
  renewal_date: string | null;
  last_activity_at: string | null;
  days_since_activity: number;
  created_at: string | null;
}

export interface Ticket {
  id: number;
  company_id: number;
  company_name: string | null;
  contact_id: number;
  contact_name: string | null;
  subject: string;
  description: string;
  priority: "low" | "medium" | "high" | "urgent";
  status: "open" | "in_progress" | "escalated" | "resolved";
  created_at: string | null;
  resolved_at: string | null;
}

export interface EmailDraft {
  id: number;
  contact_id: number;
  deal_id: number | null;
  to_email: string;
  subject: string;
  body: string;
  status: "draft" | "pending_approval" | "sent" | "rejected";
  created_at: string | null;
  sent_at: string | null;
}

export interface AuditLogItem {
  id: number;
  thread_id: string;
  actor: string;
  agent_name: string;
  tool_name: string;
  entity_type: string;
  entity_id: number | null;
  before: Record<string, unknown>;
  after: Record<string, unknown>;
  hitl_decision: string;
  created_at: string | null;
}

export interface WorkspaceFileEntry {
  path: string;
  virtual_path: string;
  size_bytes: number;
}

export interface PendingApprovalItem {
  interrupt_id: string;
  thread_id: string;
  agent_name: string;
  tool_name: string;
  risk_tier: "tier_2" | "tier_3";
  args: Record<string, unknown>;
  allowed_decisions: string[];
}

export interface UIArtifact {
  type:
    | "analytics_view"
    | "action_queue"
    | "call_brief"
    | "table"
    | "deal_card"
    | "email_draft"
    | "markdown_report";
  title: string;
  data: Record<string, unknown>;
}

export interface PlanTodo {
  id?: string;
  content?: string;
  title?: string;
  status: string;
}

export interface SubagentActivity {
  agent: string;
  status: "started" | "completed";
  summary: string;
}

export interface ToolActivity {
  tool: string;
  status: "running" | "done";
  args?: Record<string, unknown>;
}

export interface ChatTurn {
  id: string;
  role: "user" | "assistant";
  content: string;
  todos?: PlanTodo[];
  subagents?: SubagentActivity[];
  tools?: ToolActivity[];
  artifacts?: UIArtifact[];
  interrupts?: PendingApprovalItem[];
  streaming?: boolean;
}

export interface ThreadSummary {
  thread_id: string;
  last_message_preview: string;
  message_count: number;
  has_pending_interrupt: boolean;
  updated_at: string;
}

export interface ThreadMessage {
  id: string | null;
  type: string;
  name: string | null;
  content: string;
  tool_calls: Array<{ name?: string; args?: Record<string, unknown> }>;
}

export interface ThreadStateResponse {
  thread_id: string;
  messages: ThreadMessage[];
  todos: PlanTodo[];
  pending_interrupts: PendingApprovalItem[];
}

export interface CompanyCreateInput {
  name: string;
  domain?: string;
  industry?: string;
  employee_count?: number;
  arr?: number;
  tier?: Company["tier"];
  health_score?: number;
}

export interface ContactCreateInput {
  company_id: number;
  full_name: string;
  email: string;
  phone?: string;
  job_title?: string;
  lead_score?: number;
  lead_status?: Contact["lead_status"];
}

export interface DealCreateInput {
  company_id: number;
  contact_id: number;
  title: string;
  deal_type?: Deal["deal_type"];
  amount: number;
  stage?: Deal["stage"];
  probability?: number;
  owner?: string;
}

export interface DealUpdateInput {
  title?: string;
  deal_type?: Deal["deal_type"];
  amount?: number;
  stage?: Deal["stage"];
  probability?: number;
  owner?: string;
  expected_close_date?: string | null;
  renewal_date?: string | null;
}

export interface Deal360 {
  deal: Deal;
  company: Company | null;
  contact: Contact | null;
  activities: Activity[];
  open_company_tickets: Ticket[];
  email_drafts: EmailDraft[];
}

export interface ActivityCreateInput {
  entity_type: "contact" | "deal" | "company";
  entity_id: number;
  activity_type?: "call" | "email" | "meeting" | "note" | "task" | "site_visit";
  summary: string;
  outcome?: string;
  status?: Activity["status"];
}

export interface ActivityUpdateInput {
  activity_type?: "call" | "email" | "meeting" | "note" | "task" | "site_visit";
  summary?: string;
  outcome?: string;
  status?: Activity["status"];
  due_at?: string | null;
}

export interface TicketCreateInput {
  company_id: number;
  contact_id: number;
  subject: string;
  description?: string;
  priority?: Ticket["priority"];
}

export interface TicketUpdateInput {
  priority?: Ticket["priority"];
  status?: Ticket["status"];
}

export interface EmailDraftCreateInput {
  contact_id: number;
  deal_id?: number | null;
  subject: string;
  body: string;
}
