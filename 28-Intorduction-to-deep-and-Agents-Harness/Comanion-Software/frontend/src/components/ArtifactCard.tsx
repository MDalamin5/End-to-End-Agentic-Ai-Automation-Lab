import { FileText, Mail, PhoneCall, Table, Briefcase, ListChecks } from "lucide-react";
import type { UIArtifact } from "../api/types";

function iconFor(type: UIArtifact["type"]) {
  switch (type) {
    case "call_brief":
      return <PhoneCall className="h-4 w-4 text-emerald-400" />;
    case "email_draft":
      return <Mail className="h-4 w-4 text-sky-400" />;
    case "deal_card":
      return <Briefcase className="h-4 w-4 text-amber-400" />;
    case "table":
      return <Table className="h-4 w-4 text-violet-400" />;
    case "action_queue":
      return <ListChecks className="h-4 w-4 text-indigo-400" />;
    default:
      return <FileText className="h-4 w-4 text-slate-300" />;
  }
}

export function ArtifactCard({ artifact }: { artifact: UIArtifact }) {
  return (
    <div className="mt-2.5 rounded-xl border border-indigo-500/30 bg-slate-950/90 p-3">
      <div className="flex items-center justify-between gap-2 border-b border-slate-800 pb-2">
        <div className="flex items-center gap-2 text-xs font-semibold text-white">
          {iconFor(artifact.type)}
          <span>{artifact.title}</span>
        </div>
        <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] uppercase tracking-wide text-slate-300">
          {artifact.type.replace("_", " ")}
        </span>
      </div>
      <pre className="mt-2 max-h-56 overflow-auto whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-slate-300">
        {JSON.stringify(artifact.data, null, 2)}
      </pre>
    </div>
  );
}
