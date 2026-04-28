import Link from "next/link";
import { useRouter } from "next/router";
import { useEffect, useState } from "react";
import clsx from "clsx";
import { getMlHealth } from "../services/api";

const nav = [
  { href: "/dashboard", label: "Dashboard", icon: GridIcon },
  { href: "/upload", label: "Upload Resumes", icon: UploadIcon },
  { href: "/jobs", label: "Jobs", icon: BriefcaseIcon },
  { href: "/audit", label: "Audit Reports", icon: ShieldIcon },
];

export default function Layout({ children, title }) {
  const router = useRouter();
  const [mlStatus, setMlStatus] = useState("checking"); // checking | ok | down

  useEffect(() => {
    getMlHealth()
      .then(() => setMlStatus("ok"))
      .catch(() => setMlStatus("down"));
  }, []);

  return (
    <div className="min-h-screen flex bg-paper">
      {/* Sidebar */}
      <aside className="w-60 shrink-0 flex flex-col bg-ink text-paper min-h-screen sticky top-0">
        <div className="px-6 py-7 border-b border-white/10">
          <span className="font-display text-xl tracking-tight">
            Fair<span className="text-sage-light">Hire</span>
          </span>
          <p className="text-xs text-white/40 mt-0.5 font-body">Unbiased recruitment AI</p>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-0.5">
          {nav.map(({ href, label, icon: Icon }) => {
            const active =
              router.pathname === href || router.pathname.startsWith(href + "/");
            return (
              <Link
                key={href}
                href={href}
                className={clsx(
                  "flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-body font-medium transition-all duration-150",
                  active
                    ? "bg-sage text-white"
                    : "text-white/60 hover:text-white hover:bg-white/10"
                )}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {label}
              </Link>
            );
          })}
        </nav>

        {/* ML status indicator */}
        <div className="px-4 py-3 mx-3 mb-3 rounded-lg bg-white/5 border border-white/10">
          <p className="text-xs font-body font-semibold text-white/40 uppercase tracking-wide mb-1.5">
            ML API
          </p>
          <div className="flex items-center gap-2">
            <span
              className={clsx("w-2 h-2 rounded-full shrink-0", {
                "bg-yellow-400 animate-pulse": mlStatus === "checking",
                "bg-green-400": mlStatus === "ok",
                "bg-red-400": mlStatus === "down",
              })}
            />
            <span className="text-xs font-body text-white/60 capitalize">{mlStatus}</span>
            {mlStatus === "down" && (
              <span className="text-xs text-red-400 font-body ml-auto">Check logs</span>
            )}
          </div>
        </div>

        <div className="px-6 py-4 border-t border-white/10">
          <p className="text-xs text-white/30 font-body">v1.0.0 · MIT License</p>
        </div>
      </aside>

      {/* Main */}
      <main className="flex-1 overflow-auto">
        <div className="max-w-6xl mx-auto px-8 py-8">
          {title && <h1 className="font-display text-3xl text-ink mb-6">{title}</h1>}
          {children}
        </div>
      </main>
    </div>
  );
}

// ── Icons ──────────────────────────────────────────────────────────────────
function GridIcon({ className }) {
  return (
    <svg className={className} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}>
      <rect x="3" y="3" width="7" height="7" rx="1" /><rect x="14" y="3" width="7" height="7" rx="1" />
      <rect x="3" y="14" width="7" height="7" rx="1" /><rect x="14" y="14" width="7" height="7" rx="1" />
    </svg>
  );
}
function UploadIcon({ className }) {
  return (
    <svg className={className} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}>
      <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M17 8l-5-5-5 5M12 3v12" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}
function BriefcaseIcon({ className }) {
  return (
    <svg className={className} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}>
      <rect x="2" y="7" width="20" height="14" rx="2" />
      <path d="M16 7V5a2 2 0 00-2-2h-4a2 2 0 00-2 2v2M12 12v.01" strokeLinecap="round" />
    </svg>
  );
}
function ShieldIcon({ className }) {
  return (
    <svg className={className} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}>
      <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}
