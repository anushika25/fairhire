import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, Cell,
} from "recharts";

export function ScoreDistributionChart({ candidates }) {
  const buckets = [
    { label: "0–20", min: 0, max: 0.2 },
    { label: "20–40", min: 0.2, max: 0.4 },
    { label: "40–60", min: 0.4, max: 0.6 },
    { label: "60–80", min: 0.6, max: 0.8 },
    { label: "80–100", min: 0.8, max: 1.01 },
  ].map((b) => ({
    ...b,
    count: candidates.filter(
      (c) => c.finalScore >= b.min && c.finalScore < b.max
    ).length,
  }));

  return (
    <ResponsiveContainer width="100%" height={180}>
      <BarChart data={buckets} barCategoryGap="30%">
        <XAxis dataKey="label" tick={{ fontSize: 11, fontFamily: "DM Sans", fill: "#718096" }} axisLine={false} tickLine={false} />
        <YAxis tick={{ fontSize: 11, fontFamily: "DM Sans", fill: "#718096" }} axisLine={false} tickLine={false} allowDecimals={false} />
        <Tooltip
          contentStyle={{ fontFamily: "DM Sans", fontSize: 12, borderRadius: 8, border: "1px solid #EDE9E0" }}
          cursor={{ fill: "#F5F2EC" }}
        />
        <Bar dataKey="count" radius={[4, 4, 0, 0]} name="Candidates">
          {buckets.map((b, i) => (
            <Cell key={i} fill={b.min >= 0.6 ? "#4A7C59" : b.min >= 0.4 ? "#C8873A" : "#CBD5E0"} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function TierBreakdownChart({ tiers }) {
  const data = Object.entries(tiers).map(([name, value]) => ({ name, value }));
  const COLORS = { "Strong Match": "#4A7C59", "Good Match": "#6A9E78", "Marginal Match": "#C8873A", "Poor Match": "#C0392B" };

  return (
    <div className="space-y-2">
      {data.map(({ name, value }) => {
        const total = data.reduce((a, b) => a + b.value, 0);
        const pct = total > 0 ? Math.round((value / total) * 100) : 0;
        return (
          <div key={name} className="space-y-1">
            <div className="flex justify-between text-xs font-body">
              <span className="text-ink/70">{name}</span>
              <span className="font-medium text-ink">{value} <span className="text-ink/40">({pct}%)</span></span>
            </div>
            <div className="h-1.5 rounded-full bg-surface-3 overflow-hidden">
              <div className="h-full rounded-full transition-all duration-700"
                style={{ width: `${pct}%`, backgroundColor: COLORS[name] || "#CBD5E0" }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function FairnessRadar({ groupStats }) {
  if (!groupStats) return null;
  const data = Object.entries(groupStats).map(([group, stats]) => ({
    group,
    "Selection Rate": Math.round((stats.selection_rate || 0) * 100),
    "Avg Score": Math.round((stats.mean_score || 0) * 100),
  }));

  return (
    <ResponsiveContainer width="100%" height={220}>
      <RadarChart data={data}>
        <PolarGrid stroke="#EDE9E0" />
        <PolarAngleAxis dataKey="group" tick={{ fontSize: 11, fontFamily: "DM Sans", fill: "#718096" }} />
        <Radar name="Selection Rate" dataKey="Selection Rate" stroke="#4A7C59" fill="#4A7C59" fillOpacity={0.15} />
        <Radar name="Avg Score" dataKey="Avg Score" stroke="#C8873A" fill="#C8873A" fillOpacity={0.1} />
        <Tooltip contentStyle={{ fontFamily: "DM Sans", fontSize: 12, borderRadius: 8 }} />
      </RadarChart>
    </ResponsiveContainer>
  );
}
