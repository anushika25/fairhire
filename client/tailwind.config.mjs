/** @type {import('tailwindcss').Config} */
export default {
  content: ["./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#0D0D0D",
        paper: "#F5F2EC",
        sage: "#4A7C59",
        "sage-light": "#6A9E78",
        "sage-dark": "#2E5238",
        amber: "#C8873A",
        "amber-light": "#E5A85A",
        slate: "#4A5568",
        "slate-light": "#718096",
        danger: "#C0392B",
        "danger-light": "#E74C3C",
        success: "#27AE60",
        "surface-1": "#FFFFFF",
        "surface-2": "#F8F6F1",
        "surface-3": "#EDE9E0",
      },
      fontFamily: {
        display: ["'DM Serif Display'", "Georgia", "serif"],
        body: ["'DM Sans'", "system-ui", "sans-serif"],
        mono: ["'DM Mono'", "monospace"],
      },
      boxShadow: {
        card: "0 1px 3px rgba(0,0,0,0.08), 0 4px 16px rgba(0,0,0,0.04)",
        "card-hover": "0 4px 12px rgba(0,0,0,0.12), 0 8px 32px rgba(0,0,0,0.06)",
        inset: "inset 0 1px 3px rgba(0,0,0,0.08)",
      },
    },
  },
  plugins: [],
};
