import type { NextConfig } from "next";

// The browser only talks to this site; Next forwards /api/v1 to FastAPI, so no CORS is needed.
const API_URL = process.env.API_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  rewrites: async () => [{ source: "/api/v1/:path*", destination: `${API_URL}/api/v1/:path*` }],
};

export default nextConfig;
