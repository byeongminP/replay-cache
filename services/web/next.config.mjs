const dev = process.env.NODE_ENV === "development";
const replay = process.env.DEV_REPLAY_URL ?? "http://localhost:8787";
const workbench = process.env.DEV_WORKBENCH_URL ?? "http://localhost:8788";

/** @type {import('next').NextConfig} */
const config = dev
  ? {
      // Dev-only: mirrors the nginx proxy routes.
      async rewrites() {
        return [
          { source: "/__replay/:path*", destination: `${replay}/__replay/:path*` },
          { source: "/v1beta/:path*", destination: `${replay}/v1beta/:path*` },
          { source: "/api/:path*", destination: `${workbench}/api/:path*` },
        ];
      },
    }
  : { output: "export", trailingSlash: true };

export default config;
