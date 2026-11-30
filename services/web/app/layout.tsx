import type { Metadata } from "next";
import type { ReactNode } from "react";
import { Nav } from "../components/Nav.tsx";
import "./globals.css";

export const metadata: Metadata = {
  title: "ReplayCache",
  description: "Explore ReplayCache request flows, cache state, and recovery with real gateway scenarios.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <Nav />
        <main>{children}</main>
      </body>
    </html>
  );
}
