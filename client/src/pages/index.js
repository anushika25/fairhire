import Link from "next/link";

export default function Home() {
  return (
    <div className="min-h-screen bg-ink text-paper flex flex-col">
      {/* Nav */}
      <header className="px-8 py-5 flex items-center justify-between border-b border-white/10">
        <span className="font-display text-xl">Fair<span className="text-sage-light">Hire</span></span>
        <Link href="/dashboard" className="btn-primary text-sm">
          Open Dashboard →
        </Link>
      </header>

      {/* Hero */}
      <main className="flex-1 flex flex-col items-center justify-center text-center px-6 py-24 gap-8">
        <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full border border-sage/30 bg-sage/10 text-sage-light text-xs font-body font-medium">
          <span className="w-1.5 h-1.5 rounded-full bg-sage-light animate-pulse" />
          AI-Powered · Bias-Aware · Transparent
        </div>

        <h1 className="font-display text-5xl md:text-7xl max-w-3xl leading-tight">
          Hire on merit,<br />
          <span className="italic text-sage-light">not bias.</span>
        </h1>

        <p className="font-body text-white/50 text-lg max-w-xl leading-relaxed">
          FairHire detects biased language in job descriptions, anonymises resumes, and scores
          candidates using ML — so every hire is defensible.
        </p>

        <div className="flex items-center gap-4">
          <Link href="/dashboard" className="btn-primary px-6 py-3 text-base">
            Get Started
          </Link>
          <Link href="/jobs" className="btn-secondary bg-white/10 border-white/20 text-white hover:bg-white/20 px-6 py-3 text-base">
            Create a Job
          </Link>
        </div>
      </main>

      {/* Feature grid */}
      <section className="px-8 pb-16 grid grid-cols-1 md:grid-cols-3 gap-4 max-w-5xl mx-auto w-full">
        {[
          { title: "Bias Detection", desc: "Rule-based + ML model flags gendered, ageist, and coded language in JDs with replacement suggestions.", icon: "🔍" },
          { title: "Anonymous Scoring", desc: "Resumes are parsed and PII-stripped before scoring. Only skills and experience reach the ranking model.", icon: "🛡️" },
          { title: "Fairness Metrics", desc: "Demographic parity, disparate impact ratio, and EEOC 4/5ths rule computed automatically per cohort.", icon: "⚖️" },
        ].map(({ title, desc, icon }) => (
          <div key={title} className="bg-white/5 rounded-xl p-5 border border-white/10">
            <div className="text-2xl mb-3">{icon}</div>
            <h3 className="font-display text-lg mb-2">{title}</h3>
            <p className="text-sm text-white/50 font-body leading-relaxed">{desc}</p>
          </div>
        ))}
      </section>

      <footer className="px-8 py-5 border-t border-white/10 text-center text-xs text-white/30 font-body">
        FairHire · Open Source · MIT License
      </footer>
    </div>
  );
}
