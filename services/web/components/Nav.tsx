"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { getStats } from "../lib/api.ts";
import { fmtBytes } from "../lib/metrics.ts";
import { usePoll } from "../lib/usePoll.ts";

const TABS = [
  { href: "/", label: "Scenarios" },
  { href: "/playground/", label: "Playground" },
  { href: "/eval/", label: "Eval" },
];

export function Nav() {
  const path = usePathname();
  const { data, error } = usePoll(getStats, 2000);
  const down = error !== null;
  return (
    <header className="topbar">
      <div className="brand">
        <span className="brand-mark" aria-hidden />
        <span className="brand-name">ReplayCache</span>
      </div>
      <nav aria-label="Primary">
        {TABS.map((t) => {
          const active = t.href === "/" ? path === "/" : path.startsWith(t.href.slice(0, -1));
          return (
            <Link key={t.href} href={t.href} aria-current={active ? "page" : undefined}>
              {t.label}
            </Link>
          );
        })}
      </nav>
      <div className={`status ${down ? "status-down" : "status-up"}`}>
        <span className="dot" aria-hidden />
        <span className="status-text">
          {down ? "unreachable" : data ? `online · WAL ${fmtBytes(data.wal_bytes)}` : "connecting"}
        </span>
      </div>
    </header>
  );
}
