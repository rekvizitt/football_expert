/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./src/app/templates/**/*.html",
    "./src/app/static/js/**/*.js",
  ],
  theme: {
    extend: {
      colors: {
        primary: {
          DEFAULT: "#0b6b4f",
          light: "#0f8a66",
          dark: "#07523c",
        },
        secondary: {
          DEFAULT: "#b45309",
          dark: "#92400e",
        },
        ink: "#14181f",
        paper: "#f6f5f1",
        line: "#e4e2da",
      },
      fontFamily: {
        sans: [
          "Inter",
          "system-ui",
          "-apple-system",
          "Segoe UI",
          "Roboto",
          "Helvetica Neue",
          "Arial",
          "sans-serif",
        ],
        display: ["Lora", "Georgia", "Times New Roman", "serif"],
      },
      boxShadow: {
        card: "0 1px 2px rgba(20, 24, 31, 0.06)",
      },
      borderRadius: {
        "2xl": "0.5rem",
        "3xl": "0.75rem",
      },
    },
  },
  plugins: [],
};
