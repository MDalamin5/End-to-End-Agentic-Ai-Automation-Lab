import { useState } from "react";
import { X } from "lucide-react";
import { api } from "../api/client";
import type { Company, Contact, Deal, Ticket } from "../api/types";

export type CrmModalKind = "company" | "contact" | "deal" | "activity" | "ticket" | "draft";

interface CrmFormModalProps {
  kind: CrmModalKind;
  companies: Company[];
  contacts: Contact[];
  deals: Deal[];
  onClose: () => void;
  onSaved: () => Promise<void> | void;
}

const INPUT_CLS =
  "w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none";
const LABEL_CLS = "mb-1 block text-[11px] font-medium text-slate-300";

export function CrmFormModal({
  kind,
  companies,
  contacts,
  deals,
  onClose,
  onSaved,
}: CrmFormModalProps) {
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Company state
  const [compName, setCompName] = useState("");
  const [compDomain, setCompDomain] = useState("");
  const [compIndustry, setCompIndustry] = useState("B2B SaaS");
  const [compTier, setCompTier] = useState<Company["tier"]>("smb");
  const [compArr, setCompArr] = useState("60000");
  const [compHealth, setCompHealth] = useState("80");

  // Contact state
  const [contactCompanyId, setContactCompanyId] = useState(String(companies[0]?.id ?? 1));
  const [contactName, setContactName] = useState("");
  const [contactEmail, setContactEmail] = useState("");
  const [contactTitle, setContactTitle] = useState("VP Marketing");
  const [contactScore, setContactScore] = useState("70");
  const [contactStatus, setContactStatus] = useState<Contact["lead_status"]>("new");

  // Deal state
  const [dealCompanyId, setDealCompanyId] = useState(String(companies[0]?.id ?? 1));
  const [dealContactId, setDealContactId] = useState(String(contacts[0]?.id ?? 1));
  const [dealTitle, setDealTitle] = useState("");
  const [dealType, setDealType] = useState<Deal["deal_type"]>("project");
  const [dealAmount, setDealAmount] = useState("15000");
  const [dealStage, setDealStage] = useState<Deal["stage"]>("discovery");

  // Activity state
  const [actEntityType, setActEntityType] = useState<"deal" | "contact" | "company">("deal");
  const [actEntityId, setActEntityId] = useState(String(deals[0]?.id ?? contacts[0]?.id ?? 1));
  const [actType, setActType] = useState<
    "call" | "email" | "meeting" | "note" | "task" | "site_visit"
  >("call");
  const [actSummary, setActSummary] = useState("");
  const [actStatus, setActStatus] = useState<"planned" | "completed">("planned");

  // Ticket state
  const [ticketCompanyId, setTicketCompanyId] = useState(String(companies[0]?.id ?? 1));
  const [ticketContactId, setTicketContactId] = useState(String(contacts[0]?.id ?? 1));
  const [ticketSubject, setTicketSubject] = useState("");
  const [ticketDesc, setTicketDesc] = useState("");
  const [ticketPriority, setTicketPriority] = useState<Ticket["priority"]>("high");

  // Draft state
  const [draftContactId, setDraftContactId] = useState(String(contacts[0]?.id ?? 1));
  const [draftDealId, setDraftDealId] = useState("");
  const [draftSubject, setDraftSubject] = useState("");
  const [draftBody, setDraftBody] = useState("");

  const titleMap: Record<CrmModalKind, string> = {
    company: "New Company",
    contact: "New Contact",
    deal: "New Deal",
    activity: "Log Activity",
    ticket: "New Support Ticket",
    draft: "New Email Draft",
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      if (kind === "company") {
        await api.createCompany({
          name: compName.trim(),
          domain: compDomain.trim(),
          industry: compIndustry.trim(),
          tier: compTier,
          arr: Number(compArr) || 0,
          health_score: Number(compHealth) || 75,
        });
      } else if (kind === "contact") {
        await api.createContact({
          company_id: Number(contactCompanyId),
          full_name: contactName.trim(),
          email: contactEmail.trim(),
          job_title: contactTitle.trim(),
          lead_score: Number(contactScore) || 50,
          lead_status: contactStatus,
        });
      } else if (kind === "deal") {
        await api.createDeal({
          company_id: Number(dealCompanyId),
          contact_id: Number(dealContactId),
          title: dealTitle.trim(),
          deal_type: dealType,
          amount: Number(dealAmount) || 0,
          stage: dealStage,
        });
      } else if (kind === "activity") {
        await api.createActivity({
          entity_type: actEntityType,
          entity_id: Number(actEntityId),
          activity_type: actType,
          summary: actSummary.trim(),
          status: actStatus,
        });
      } else if (kind === "ticket") {
        await api.createTicket({
          company_id: Number(ticketCompanyId),
          contact_id: Number(ticketContactId),
          subject: ticketSubject.trim(),
          description: ticketDesc.trim(),
          priority: ticketPriority,
        });
      } else if (kind === "draft") {
        await api.createEmailDraft({
          contact_id: Number(draftContactId),
          deal_id: draftDealId ? Number(draftDealId) : null,
          subject: draftSubject.trim(),
          body: draftBody.trim(),
        });
      }
      await onSaved();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm">
      <div className="w-full max-w-lg rounded-2xl border border-slate-700 bg-slate-900 p-5 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <h3 className="text-sm font-semibold text-white">{titleMap[kind]}</h3>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="mt-4 space-y-3">
          {kind === "company" && (
            <>
              <div>
                <label className={LABEL_CLS}>Company Name *</label>
                <input
                  required
                  value={compName}
                  onChange={(e) => setCompName(e.target.value)}
                  placeholder="Acme Digital"
                  className={INPUT_CLS}
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className={LABEL_CLS}>Domain</label>
                  <input
                    value={compDomain}
                    onChange={(e) => setCompDomain(e.target.value)}
                    placeholder="acmedigital.io"
                    className={INPUT_CLS}
                  />
                </div>
                <div>
                  <label className={LABEL_CLS}>Industry</label>
                  <input
                    value={compIndustry}
                    onChange={(e) => setCompIndustry(e.target.value)}
                    className={INPUT_CLS}
                  />
                </div>
              </div>
              <div className="grid grid-cols-3 gap-3">
                <div>
                  <label className={LABEL_CLS}>Tier</label>
                  <select
                    value={compTier}
                    onChange={(e) => setCompTier(e.target.value as Company["tier"])}
                    className={INPUT_CLS}
                  >
                    <option value="smb">SMB</option>
                    <option value="mid">Mid</option>
                    <option value="enterprise">Enterprise</option>
                  </select>
                </div>
                <div>
                  <label className={LABEL_CLS}>ARR ($)</label>
                  <input
                    type="number"
                    min="0"
                    value={compArr}
                    onChange={(e) => setCompArr(e.target.value)}
                    className={INPUT_CLS}
                  />
                </div>
                <div>
                  <label className={LABEL_CLS}>Health (0-100)</label>
                  <input
                    type="number"
                    min="0"
                    max="100"
                    value={compHealth}
                    onChange={(e) => setCompHealth(e.target.value)}
                    className={INPUT_CLS}
                  />
                </div>
              </div>
            </>
          )}

          {kind === "contact" && (
            <>
              <div>
                <label className={LABEL_CLS}>Company *</label>
                <select
                  value={contactCompanyId}
                  onChange={(e) => setContactCompanyId(e.target.value)}
                  className={INPUT_CLS}
                >
                  {companies.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name}
                    </option>
                  ))}
                </select>
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className={LABEL_CLS}>Full Name *</label>
                  <input
                    required
                    value={contactName}
                    onChange={(e) => setContactName(e.target.value)}
                    placeholder="Jordan Patel"
                    className={INPUT_CLS}
                  />
                </div>
                <div>
                  <label className={LABEL_CLS}>Email *</label>
                  <input
                    required
                    type="email"
                    value={contactEmail}
                    onChange={(e) => setContactEmail(e.target.value)}
                    placeholder="jordan@acmedigital.io"
                    className={INPUT_CLS}
                  />
                </div>
              </div>
              <div className="grid grid-cols-3 gap-3">
                <div>
                  <label className={LABEL_CLS}>Job Title</label>
                  <input
                    value={contactTitle}
                    onChange={(e) => setContactTitle(e.target.value)}
                    className={INPUT_CLS}
                  />
                </div>
                <div>
                  <label className={LABEL_CLS}>Status</label>
                  <select
                    value={contactStatus}
                    onChange={(e) => setContactStatus(e.target.value as Contact["lead_status"])}
                    className={INPUT_CLS}
                  >
                    <option value="new">New</option>
                    <option value="qualified">Qualified</option>
                    <option value="nurturing">Nurturing</option>
                    <option value="disqualified">Disqualified</option>
                  </select>
                </div>
                <div>
                  <label className={LABEL_CLS}>ICP Score</label>
                  <input
                    type="number"
                    min="0"
                    max="100"
                    value={contactScore}
                    onChange={(e) => setContactScore(e.target.value)}
                    className={INPUT_CLS}
                  />
                </div>
              </div>
            </>
          )}

          {kind === "deal" && (
            <>
              <div>
                <label className={LABEL_CLS}>Deal Title *</label>
                <input
                  required
                  value={dealTitle}
                  onChange={(e) => setDealTitle(e.target.value)}
                  placeholder="Q3 Webflow & CRO Retainer"
                  className={INPUT_CLS}
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className={LABEL_CLS}>Company *</label>
                  <select
                    value={dealCompanyId}
                    onChange={(e) => setDealCompanyId(e.target.value)}
                    className={INPUT_CLS}
                  >
                    {companies.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className={LABEL_CLS}>Primary Contact *</label>
                  <select
                    value={dealContactId}
                    onChange={(e) => setDealContactId(e.target.value)}
                    className={INPUT_CLS}
                  >
                    {contacts.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.full_name} ({c.company_name})
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              <div className="grid grid-cols-3 gap-3">
                <div>
                  <label className={LABEL_CLS}>Type</label>
                  <select
                    value={dealType}
                    onChange={(e) => setDealType(e.target.value as Deal["deal_type"])}
                    className={INPUT_CLS}
                  >
                    <option value="project">Project</option>
                    <option value="retainer">Retainer</option>
                    <option value="discovery_sprint">Discovery Sprint</option>
                  </select>
                </div>
                <div>
                  <label className={LABEL_CLS}>Amount ($) *</label>
                  <input
                    required
                    type="number"
                    min="0"
                    value={dealAmount}
                    onChange={(e) => setDealAmount(e.target.value)}
                    className={INPUT_CLS}
                  />
                </div>
                <div>
                  <label className={LABEL_CLS}>Stage</label>
                  <select
                    value={dealStage}
                    onChange={(e) => setDealStage(e.target.value as Deal["stage"])}
                    className={INPUT_CLS}
                  >
                    <option value="inbound">Inbound</option>
                    <option value="discovery">Discovery</option>
                    <option value="proposal_sent">Proposal Sent</option>
                    <option value="negotiation">Negotiation</option>
                    <option value="closed_won">Closed Won</option>
                    <option value="closed_lost">Closed Lost</option>
                  </select>
                </div>
              </div>
            </>
          )}

          {kind === "activity" && (
            <>
              <div className="grid grid-cols-3 gap-3">
                <div>
                  <label className={LABEL_CLS}>Entity Type</label>
                  <select
                    value={actEntityType}
                    onChange={(e) =>
                      setActEntityType(e.target.value as "deal" | "contact" | "company")
                    }
                    className={INPUT_CLS}
                  >
                    <option value="deal">Deal</option>
                    <option value="contact">Contact</option>
                    <option value="company">Company</option>
                  </select>
                </div>
                <div>
                  <label className={LABEL_CLS}>Entity ID *</label>
                  <input
                    required
                    type="number"
                    min="1"
                    value={actEntityId}
                    onChange={(e) => setActEntityId(e.target.value)}
                    className={INPUT_CLS}
                  />
                </div>
                <div>
                  <label className={LABEL_CLS}>Type</label>
                  <select
                    value={actType}
                    onChange={(e) =>
                      setActType(
                        e.target.value as
                          | "call"
                          | "email"
                          | "meeting"
                          | "note"
                          | "task"
                          | "site_visit"
                      )
                    }
                    className={INPUT_CLS}
                  >
                    <option value="call">Call</option>
                    <option value="meeting">Meeting</option>
                    <option value="task">Task</option>
                    <option value="site_visit">Site Visit</option>
                    <option value="email">Email</option>
                    <option value="note">Note</option>
                  </select>
                </div>
              </div>
              <div>
                <label className={LABEL_CLS}>Summary *</label>
                <input
                  required
                  value={actSummary}
                  onChange={(e) => setActSummary(e.target.value)}
                  placeholder="Follow up on proposal timeline"
                  className={INPUT_CLS}
                />
              </div>
              <div>
                <label className={LABEL_CLS}>Status</label>
                <select
                  value={actStatus}
                  onChange={(e) => setActStatus(e.target.value as "planned" | "completed")}
                  className={INPUT_CLS}
                >
                  <option value="planned">Planned</option>
                  <option value="completed">Completed</option>
                </select>
              </div>
            </>
          )}

          {kind === "ticket" && (
            <>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className={LABEL_CLS}>Company *</label>
                  <select
                    value={ticketCompanyId}
                    onChange={(e) => setTicketCompanyId(e.target.value)}
                    className={INPUT_CLS}
                  >
                    {companies.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className={LABEL_CLS}>Contact *</label>
                  <select
                    value={ticketContactId}
                    onChange={(e) => setTicketContactId(e.target.value)}
                    className={INPUT_CLS}
                  >
                    {contacts.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.full_name}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              <div>
                <label className={LABEL_CLS}>Subject *</label>
                <input
                  required
                  value={ticketSubject}
                  onChange={(e) => setTicketSubject(e.target.value)}
                  placeholder="Analytics tracking broken on checkout"
                  className={INPUT_CLS}
                />
              </div>
              <div>
                <label className={LABEL_CLS}>Priority</label>
                <select
                  value={ticketPriority}
                  onChange={(e) => setTicketPriority(e.target.value as Ticket["priority"])}
                  className={INPUT_CLS}
                >
                  <option value="low">Low</option>
                  <option value="medium">Medium</option>
                  <option value="high">High</option>
                  <option value="urgent">Urgent</option>
                </select>
              </div>
              <div>
                <label className={LABEL_CLS}>Description</label>
                <textarea
                  rows={3}
                  value={ticketDesc}
                  onChange={(e) => setTicketDesc(e.target.value)}
                  className={INPUT_CLS}
                />
              </div>
            </>
          )}

          {kind === "draft" && (
            <>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className={LABEL_CLS}>Recipient Contact *</label>
                  <select
                    value={draftContactId}
                    onChange={(e) => setDraftContactId(e.target.value)}
                    className={INPUT_CLS}
                  >
                    {contacts.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.full_name} ({c.email})
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className={LABEL_CLS}>Related Deal (optional)</label>
                  <select
                    value={draftDealId}
                    onChange={(e) => setDraftDealId(e.target.value)}
                    className={INPUT_CLS}
                  >
                    <option value="">None</option>
                    {deals.map((d) => (
                      <option key={d.id} value={d.id}>
                        {d.title}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              <div>
                <label className={LABEL_CLS}>Subject *</label>
                <input
                  required
                  value={draftSubject}
                  onChange={(e) => setDraftSubject(e.target.value)}
                  placeholder="Quick check-in on next week's sprint"
                  className={INPUT_CLS}
                />
              </div>
              <div>
                <label className={LABEL_CLS}>Body *</label>
                <textarea
                  required
                  rows={4}
                  value={draftBody}
                  onChange={(e) => setDraftBody(e.target.value)}
                  placeholder="Hi ..., wanted to follow up on..."
                  className={INPUT_CLS}
                />
              </div>
            </>
          )}

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 p-2 text-xs text-rose-200">
              {error}
            </div>
          )}

          <div className="flex justify-end gap-2 border-t border-slate-800 pt-3">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              {submitting ? "Saving..." : "Save"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
