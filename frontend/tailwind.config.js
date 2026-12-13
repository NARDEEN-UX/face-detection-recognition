/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#172033",
        panel: "#24344a",
        line: "#3b4b63",
        ink: "#f8fafc",
        muted: "#94a3b8",
        slate: {
          900: "#24344a",
          950: "#172033",
        },
      },
      boxShadow: {
        glow: "0 0 0 1px rgba(34,211,238,.12), 0 20px 60px rgba(2,8,23,.35)",
      },
      animation: {
        "pulse-soft": "pulse-soft 2.2s ease-in-out infinite",
        "slide-up": "slide-up .35s ease-out both",
      },
      keyframes: {
        "pulse-soft": { "0%, 100%": { opacity: ".55" }, "50%": { opacity: "1" } },
        "slide-up": { from: { opacity: "0", transform: "translateY(8px)" }, to: { opacity: "1", transform: "translateY(0)" } },
      },
    },
  },
  plugins: [],
};
