import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` serves the page on port 5173 and passes /api on to the FastAPI server.
// `npm run build` writes the page to dist/, which the FastAPI server then serves itself.
// `npm test` runs the page's tests in a simulated browser (jsdom), with a stand-in server.
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.jsx"],
  },
});
