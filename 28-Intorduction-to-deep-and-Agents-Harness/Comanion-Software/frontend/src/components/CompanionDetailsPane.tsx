import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  BarChart3,
  ChevronLeft,
  ChevronRight,
  Download,
  LayoutGrid,
  RefreshCw,
  Table2,
} from "lucide-react";
import { api } from "../api/client";
import type { CrmSnapshot, Deal, UIArtifact } from "../api/types";
import { ArtifactCard } from "./ArtifactCard";

interface CompanionDetailsPaneProps {
  artifacts: UIArtifact[];
  activeIndex: number;
  snapshot: CrmSnapshot | null;
  onSelectIndex: (idx: number) => void;
  onAskCompanion: (prompt: string) => void;
  onRefresh?: () => void;
}

interface KpiTile {
  label: string;
  value: string;
  sublabel?: string;
  accent?: string;
}

const CHART_COLORS = ["#6366f1", "#38bdf8", "#10b981", "#f59e0b", "#f43f5e", "#a855f7"];

function money(n: number): string {
  if (n >= 1_000_000) return `$${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1000) return `$${(n / 1000).toFixed(1)}K`;
  return `$${Math.round(n)}`;
}

function parseNumeric(v: unknown): number | null {
  if (typeof v === "number" && Number.isFinite(v)) return v;
  if (typeof v === "string") {
    const cleaned = v.replace(/[$,%\s,]/g, "");
    if (!cleaned) return null;
    const n = Number(cleaned);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

function downloadCsv(filename: string, columns: string[], rows: Record<string, unknown>[]) {
  const escapeCell = (val: unknown) => {
    const s = val === null || val === undefined ? "" : String(val);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const header = columns.map(escapeCell).join(",");
  const body = rows.map((r) => columns.map((c) => escapeCell(r[c])).join(",")).join("\n");
  const blob = new Blob([`${header}\n${body}`], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

function normalizeRows(
  rawColumns: unknown,
  rawRows: unknown
): { columns: string[]; rows: Record<string, unknown>[] } {
  const arrRows = Array.isArray(rawRows) ? rawRows : [];
  if (arrRows.length === 0) {
    return {
      columns: Array.isArray(rawColumns) ? rawColumns.map(String) : [],
      rows: [],
    };
  }
  const isObj = typeof arrRows[0] === "object" && arrRows[0] !== null && !Array.isArray(arrRows[0]);
  const cols =
    Array.isArray(rawColumns) && rawColumns.length > 0
      ? rawColumns.map(String)
      : isObj
        ? Object.keys(arrRows[0] as Record<string, unknown>)
        : ["value"];

  const rows: Record<string, unknown>[] = arrRows.map((row) => {
    if (isObj) return row as Record<string, unknown>;
    if (Array.isArray(row)) {
      const obj: Record<string, unknown> = {};
      cols.forEach((c, idx) => {
        obj[c] = row[idx];
      });
      return obj;
    }
    return { [cols[0]]: row };
  });
  return { columns: cols, rows };
}

export function CompanionDetailsPane({
  artifacts,
  activeIndex,
  snapshot,
  onSelectIndex,
  onAskCompanion,
  onRefresh,
}: CompanionDetailsPaneProps) {
  const [liveDeals, setLiveDeals] = useState<Deal[]>([]);
  const [viewMode, setViewMode] = useState<"both" | "chart" | "table">("both");
  const [categoryFilter, setCategoryFilter] = useState<string>("all");

  useEffect(() => {
    let active = true;
    api
      .getDeals()
      .then((d) => {
        if (active) setLiveDeals(d);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [snapshot]);

  // Reset filter when switching artifacts
  useEffect(() => {
    setCategoryFilter("all");
  }, [activeIndex, artifacts.length]);

  const activeArtifact: UIArtifact | null =
    artifacts.length > 0 ? artifacts[Math.min(activeIndex, artifacts.length - 1)] : null;

  // Synthesize a rich Live CRM Analytics artifact when no chat artifact is selected yet
  const effectiveArtifact = useMemo<UIArtifact>(() => {
    if (activeArtifact) return activeArtifact;

    const byStage = new Map<string, number>();
    const byType = new Map<string, number>();
    for (const d of liveDeals) {
      byStage.set(d.stage, (byStage.get(d.stage) ?? 0) + d.amount);
      byType.set(d.deal_type, (byType.get(d.deal_type) ?? 0) + d.amount);
    }

    return {
      type: "analytics_view",
      title: "Agency Pipeline & Revenue Overview",
      data: {
        subtitle: `Live CRM snapshot · ${liveDeals.length} deals`,
        kpis: [
          {
            label: "Open Pipeline",
            value: money(snapshot?.open_pipeline_value ?? 0),
            sublabel: `${snapshot?.open_deals_count ?? 0} open deals`,
          },
          {
            label: "Weighted Forecast",
            value: money(snapshot?.weighted_pipeline_value ?? 0),
            sublabel: "Probability adjusted",
            accent: "emerald",
          },
          {
            label: "Retainer MRR",
            value: money(snapshot?.retainer_mrr ?? 0),
            sublabel: "Recurring monthly",
          },
          {
            label: "Stale Deals",
            value: String(snapshot?.stale_deals_count ?? 0),
            sublabel: "Past follow-up SLA",
          },
          {
            label: "Urgent Tickets",
            value: String(snapshot?.urgent_tickets_count ?? 0),
            sublabel: "Churn risk",
          },
          {
            label: "Pending HITL",
            value: String(snapshot?.pending_approvals_count ?? 0),
            sublabel: "Awaiting approval",
          },
        ],
        chart: {
          kind: "bar",
          title: "Pipeline Value by Stage",
          series: Array.from(byStage.entries()).map(([name, value]) => ({
            name: name.replace("_", " "),
            value,
          })),
        },
        donut: {
          title: "Revenue Mix by Deal Type",
          series: Array.from(byType.entries()).map(([name, value]) => ({
            name: name.replace("_", " "),
            value,
          })),
        },
        filter_key: "stage",
        columns: ["title", "company_name", "stage", "deal_type", "amount", "days_since_activity"],
        rows: liveDeals.map((d) => ({
          title: d.title,
          company_name: d.company_name ?? "-",
          stage: d.stage,
          deal_type: d.deal_type,
          amount: d.amount,
          days_since_activity: `${d.days_since_activity}d`,
        })),
      },
    };
  }, [activeArtifact, liveDeals, snapshot]);

  const isAnalytical =
    effectiveArtifact.type === "analytics_view" || effectiveArtifact.type === "table";

  const { columns, rows } = useMemo(() => {
    if (!isAnalytical) return { columns: [], rows: [] };
    return normalizeRows(effectiveArtifact.data.columns, effectiveArtifact.data.rows);
  }, [effectiveArtifact, isAnalytical]);

  // Detect a good categorical column for filter pills (stage, status, priority, deal_type, category)
  const filterKey = useMemo(() => {
    const explicit = effectiveArtifact.data.filter_key;
    if (typeof explicit === "string" && columns.includes(explicit)) return explicit;
    return (
      columns.find((c) => ["stage", "status", "priority", "deal_type", "tier", "category"].includes(c)) ??
      null
    );
  }, [effectiveArtifact, columns]);

  const filterPills = useMemo(() => {
    if (!filterKey || rows.length === 0) return [];
    const counts = new Map<string, number>();
    for (const r of rows) {
      const val = String(r[filterKey] ?? "other");
      counts.set(val, (counts.get(val) ?? 0) + 1);
    }
    return Array.from(counts.entries());
  }, [filterKey, rows]);

  const filteredRows = useMemo(() => {
    if (!filterKey || categoryFilter === "all") return rows;
    return rows.filter((r) => String(r[filterKey] ?? "other") === categoryFilter);
  }, [rows, filterKey, categoryFilter]);

  // KPIs: use explicit kpis or auto-derive from rows
  const kpis = useMemo<KpiTile[]>(() => {
    const raw = effectiveArtifact.data.kpis;
    if (Array.isArray(raw) && raw.length > 0) {
      return raw.slice(0, 6).map((item) => {
        const obj = (typeof item === "object" && item !== null ? item : {}) as Record<string, unknown>;
        return {
          label: String(obj.label ?? "Metric"),
          value: String(obj.value ?? "-"),
          sublabel: obj.sublabel ? String(obj.sublabel) : undefined,
          accent: obj.accent ? String(obj.accent) : undefined,
        };
      });
    }
    if (rows.length === 0) return [];
    const tiles: KpiTile[] = [{ label: "Total Rows", value: String(rows.length), sublabel: "Matched records" }];
    const numCol = columns.find((c) => parseNumeric(rows[0]?.[c]) !== null);
    if (numCol) {
      const vals = rows.map((r) => parseNumeric(r[numCol]) ?? 0);
      const sum = vals.reduce((a, b) => a + b, 0);
      const avg = vals.length ? sum / vals.length : 0;
      tiles.push({
        label: `Total ${numCol.replace(/_/g, " ")}`,
        value: sum >= 1000 ? money(sum) : String(Math.round(sum)),
        accent: "emerald",
      });
      tiles.push({
        label: `Avg ${numCol.replace(/_/g, " ")}`,
        value: avg >= 1000 ? money(avg) : String(Math.round(avg)),
      });
    }
    return tiles;
  }, [effectiveArtifact, rows, columns]);

  // Bar & Donut chart series
  const barSeries = useMemo(() => {
    const chartObj = effectiveArtifact.data.chart as Record<string, unknown> | undefined;
    if (chartObj && Array.isArray(chartObj.series) && chartObj.series.length > 0) {
      return chartObj.series.map((s) => {
        const o = s as Record<string, unknown>;
        return {
          name: String(o.name ?? o[String(chartObj.x_key ?? "name")] ?? ""),
          value: parseNumeric(o.value ?? o[String(chartObj.y_key ?? "value")]) ?? 0,
        };
      });
    }
    if (rows.length === 0 || columns.length < 2) return [];
    const labelCol = columns[0];
    const numCol = columns.find((c) => parseNumeric(rows[0]?.[c]) !== null);
    if (!numCol) return [];
    return rows.slice(0, 8).map((r) => ({
      name: String(r[labelCol] ?? "").slice(0, 16),
      value: parseNumeric(r[numCol]) ?? 0,
    }));
  }, [effectiveArtifact, rows, columns]);

  const donutSeries = useMemo(() => {
    const donutObj = effectiveArtifact.data.donut as Record<string, unknown> | undefined;
    if (donutObj && Array.isArray(donutObj.series) && donutObj.series.length > 0) {
      return donutObj.series.map((s) => {
        const o = s as Record<string, unknown>;
        return { name: String(o.name ?? ""), value: parseNumeric(o.value) ?? 0 };
      });
    }
    if (!filterKey || rows.length === 0) return [];
    const counts = new Map<string, number>();
    for (const r of rows) {
      const k = String(r[filterKey] ?? "other").replace(/_/g, " ");
      counts.set(k, (counts.get(k) ?? 0) + 1);
    }
    return Array.from(counts.entries()).map(([name, value]) => ({ name, value }));
  }, [effectiveArtifact, filterKey, rows]);

  const numericTotalCol = useMemo(
    () => columns.find((c) => ["amount", "value", "weighted_value", "arr"].includes(c.toLowerCase())),
    [columns]
  );

  const totalAmount = useMemo(() => {
    if (!numericTotalCol) return null;
    return filteredRows.reduce((sum, r) => sum + (parseNumeric(r[numericTotalCol]) ?? 0), 0);
  }, [filteredRows, numericTotalCol]);

  return (
    <div className="flex h-full flex-col bg-slate-950/95">
      {/* Top DETAILS Sub-Header + Artifact Pager */}
      <div className="flex items-center justify-between border-b border-slate-800 px-5 py-2.5">
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-widest text-slate-400">
            Details
          </span>
          {!activeArtifact && (
            <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300">
              Live CRM
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {isAnalytical && (
            <div className="inline-flex overflow-hidden rounded-lg border border-slate-800 bg-slate-900 text-[11px]">
              {(
                [
                  ["both", "All", LayoutGrid],
                  ["chart", "Charts", BarChart3],
                  ["table", "Table", Table2],
                ] as const
              ).map(([mode, label, Icon]) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setViewMode(mode)}
                  className={`inline-flex items-center gap-1 px-2 py-1 transition ${
                    viewMode === mode
                      ? "bg-indigo-600 text-white"
                      : "text-slate-400 hover:text-white"
                  }`}
                >
                  <Icon className="h-3 w-3" />
                  <span>{label}</span>
                </button>
              ))}
            </div>
          )}

          {artifacts.length > 0 && (
            <div className="inline-flex items-center gap-1 text-xs text-slate-300">
              <button
                type="button"
                aria-label="Previous artifact"
                disabled={activeIndex <= 0}
                onClick={() => onSelectIndex(Math.max(0, activeIndex - 1))}
                className="rounded p-1 hover:bg-slate-800 disabled:opacity-30"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </button>
              <span className="font-mono text-[11px] text-slate-400">
                {activeIndex + 1} of {artifacts.length}
              </span>
              <button
                type="button"
                aria-label="Next artifact"
                disabled={activeIndex >= artifacts.length - 1}
                onClick={() => onSelectIndex(Math.min(artifacts.length - 1, activeIndex + 1))}
                className="rounded p-1 hover:bg-slate-800 disabled:opacity-30"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Main Scrollable Analytical Body */}
      <div className="flex-1 space-y-4 overflow-y-auto p-5">
        {/* Title & Subtitle */}
        <div>
          <div className="flex items-center gap-2">
            <LayoutGrid className="h-4 w-4 text-indigo-400" />
            <h3 className="text-base font-bold text-white">{effectiveArtifact.title}</h3>
          </div>
          {Boolean(effectiveArtifact.data.subtitle) && (
            <p className="mt-0.5 text-xs text-slate-400">
              {String(effectiveArtifact.data.subtitle)}
            </p>
          )}
        </div>

        {/* Non-analytical artifacts render cleanly full-width */}
        {!isAnalytical ? (
          <ArtifactCard artifact={effectiveArtifact} onAskCompanion={onAskCompanion} />
        ) : (
          <>
            {/* KPI Metric Strip (Meghna AI hairline grid) */}
            {kpis.length > 0 && (
              <div className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-slate-800 bg-slate-800 sm:grid-cols-3 lg:grid-cols-6">
                {kpis.map((tile, idx) => (
                  <div
                    key={idx}
                    className={`bg-slate-900/95 p-3 ${
                      tile.accent === "emerald" ? "border-l-2 border-emerald-500" : ""
                    }`}
                  >
                    <div className="truncate text-[11px] text-slate-400">{tile.label}</div>
                    <div className="mt-1 text-lg font-bold text-white">{tile.value}</div>
                    {tile.sublabel && (
                      <div className="truncate text-[10px] text-slate-500">{tile.sublabel}</div>
                    )}
                  </div>
                ))}
              </div>
            )}

            {/* Charts & Graphs Row (Recharts Bar + Donut) */}
            {(viewMode === "both" || viewMode === "chart") &&
              (barSeries.length > 0 || donutSeries.length > 0) && (
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
                  {barSeries.length > 0 && (
                    <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5 lg:col-span-7">
                      <div className="mb-2 text-xs font-semibold text-slate-200">
                        {String(
                          (effectiveArtifact.data.chart as Record<string, unknown> | undefined)
                            ?.title ?? "Breakdown Chart"
                        )}
                      </div>
                      <div className="h-52 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={barSeries} margin={{ top: 6, right: 10, left: 0, bottom: 4 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                            <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                            <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "#0f172a",
                                border: "1px solid #334155",
                                borderRadius: "8px",
                                fontSize: "11px",
                              }}
                            />
                            <Bar dataKey="value" radius={[6, 6, 0, 0]}>
                              {barSeries.map((_, idx) => (
                                <Cell key={idx} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
                              ))}
                            </Bar>
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  )}

                  {donutSeries.length > 0 && (
                    <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5 lg:col-span-5">
                      <div className="mb-2 text-xs font-semibold text-slate-200">
                        {String(
                          (effectiveArtifact.data.donut as Record<string, unknown> | undefined)
                            ?.title ?? "Distribution"
                        )}
                      </div>
                      <div className="h-52 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <PieChart>
                            <Pie
                              data={donutSeries}
                              dataKey="value"
                              nameKey="name"
                              innerRadius={42}
                              outerRadius={70}
                              paddingAngle={3}
                            >
                              {donutSeries.map((_, idx) => (
                                <Cell key={idx} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
                              ))}
                            </Pie>
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "#0f172a",
                                border: "1px solid #334155",
                                borderRadius: "8px",
                                fontSize: "11px",
                              }}
                            />
                          </PieChart>
                        </ResponsiveContainer>
                      </div>
                      <div className="mt-1 flex flex-wrap justify-center gap-2">
                        {donutSeries.map((d, idx) => (
                          <span
                            key={d.name}
                            className="inline-flex items-center gap-1 text-[10px] text-slate-300"
                          >
                            <span
                              className="h-2 w-2 rounded-full"
                              style={{ backgroundColor: CHART_COLORS[idx % CHART_COLORS.length] }}
                            />
                            {d.name}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

            {/* Filter Pills + Analytical Data Table */}
            {(viewMode === "both" || viewMode === "table") && rows.length > 0 && (
              <div className="space-y-2.5">
                {filterPills.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    <button
                      type="button"
                      onClick={() => setCategoryFilter("all")}
                      className={`rounded-md border px-2.5 py-1 text-[11px] font-medium transition ${
                        categoryFilter === "all"
                          ? "border-indigo-500 bg-indigo-600/20 text-indigo-200"
                          : "border-slate-800 bg-slate-900 text-slate-400 hover:text-white"
                      }`}
                    >
                      All {rows.length}
                    </button>
                    {filterPills.map(([val, cnt]) => (
                      <button
                        key={val}
                        type="button"
                        onClick={() => setCategoryFilter(val)}
                        className={`rounded-md border px-2.5 py-1 text-[11px] font-medium capitalize transition ${
                          categoryFilter === val
                            ? "border-indigo-500 bg-indigo-600/20 text-indigo-200"
                            : "border-slate-800 bg-slate-900 text-slate-400 hover:text-white"
                        }`}
                      >
                        {val.replace(/_/g, " ")} {cnt}
                      </button>
                    ))}
                  </div>
                )}

                <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-800 bg-slate-950/70 text-[11px] text-slate-400">
                      <tr>
                        <th className="w-8 px-3 py-2.5">#</th>
                        {columns.map((col) => (
                          <th key={col} className="px-3 py-2.5 font-medium capitalize">
                            {col.replace(/_/g, " ")}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {filteredRows.map((row, rIdx) => (
                        <tr key={rIdx} className="hover:bg-slate-800/40">
                          <td className="px-3 py-2.5 font-mono text-[11px] text-slate-500">
                            {rIdx + 1}
                          </td>
                          {columns.map((col, cIdx) => {
                            const rawVal = row[col];
                            const formatted =
                              numericTotalCol === col && typeof rawVal === "number"
                                ? money(rawVal)
                                : rawVal === null || rawVal === undefined
                                  ? "—"
                                  : String(rawVal);

                            // First column is clickable to ask about that entity in the left chat
                            if (cIdx === 0) {
                              return (
                                <td key={col} className="px-3 py-2.5">
                                  <button
                                    type="button"
                                    onClick={() =>
                                      onAskCompanion(
                                        `Give me a full status update and recommended next action for "${formatted}".`
                                      )
                                    }
                                    className="text-left font-semibold text-indigo-300 underline decoration-indigo-500/40 underline-offset-2 hover:text-indigo-200"
                                  >
                                    {formatted}
                                  </button>
                                </td>
                              );
                            }

                            return (
                              <td key={col} className="px-3 py-2.5 text-slate-200">
                                {col === filterKey ? (
                                  <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[10px] capitalize text-slate-200">
                                    {formatted.replace(/_/g, " ")}
                                  </span>
                                ) : (
                                  formatted
                                )}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                    <tfoot className="border-t border-slate-800 bg-slate-950/70 text-[11px] font-semibold text-slate-200">
                      <tr>
                        <td className="px-3 py-2" colSpan={2}>
                          All {filteredRows.length} items
                        </td>
                        {columns.slice(1).map((col) => (
                          <td key={col} className="px-3 py-2 text-emerald-300">
                            {col === numericTotalCol && totalAmount !== null
                              ? money(totalAmount)
                              : ""}
                          </td>
                        ))}
                      </tr>
                    </tfoot>
                  </table>
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {/* Bottom Utility Bar (Row count, hint, Refresh, CSV Export) */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 bg-slate-950 px-5 py-2 text-[11px] text-slate-400">
        <span>{isAnalytical ? `${filteredRows.length} rows` : effectiveArtifact.type}</span>
        <div className="flex items-center gap-3">
          <span className="hidden sm:inline text-slate-500">Select a name to ask about it.</span>
          {onRefresh && (
            <button
              type="button"
              onClick={onRefresh}
              className="inline-flex items-center gap-1 text-slate-300 hover:text-white"
            >
              <RefreshCw className="h-3 w-3" /> Refresh
            </button>
          )}
          {isAnalytical && rows.length > 0 && (
            <button
              type="button"
              onClick={() =>
                downloadCsv(
                  `${effectiveArtifact.title.toLowerCase().replace(/[^a-z0-9]+/g, "_")}.csv`,
                  columns,
                  filteredRows
                )
              }
              className="inline-flex items-center gap-1 font-medium text-indigo-300 hover:text-indigo-200"
            >
              <Download className="h-3 w-3" /> CSV
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
