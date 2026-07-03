/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#0c0a07",
        panel: "#16120c",
        raised: "#1f1a12",
        rim: "#2a2218",
        cream: { DEFAULT: "#f2e8d2", muted: "#9a8c72" },
        amber: { DEFAULT: "#f4a836", dim: "#b07b22" },
        rust: "#d96a4a",
        phosphor: "#7fb069",
      },
      fontFamily: {
        serif: ['"Fraunces"', "Georgia", "serif"],
        sans: ['"Inter"', "system-ui", "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "monospace"],
      },
      boxShadow: {
        inset: "inset 0 1px 0 rgba(244,168,54,0.06), inset 0 0 24px rgba(0,0,0,0.6)",
      },
    },
  },
  plugins: [],
};
