"use client";
import { fmtBytes, fmtTtl, ttlColor, ttlFraction } from "../lib/metrics.ts";
import type { LruEntry } from "../lib/types.ts";

const MAX_SIDE = 32;
const GRID_PX = 544; // 32 cells of 17px
const MAX_CELL_PX = 40;
const RAMP = `linear-gradient(to right, ${[1, 0.6, 0.3, 0].map(ttlColor).join(", ")})`;

/** Entries fill cells in the order given (pass newest first); color shows remaining TTL. */
export function CacheGrid({
  entries,
  capacity,
  selectedKey,
  onSelect,
}: {
  entries: LruEntry[];
  capacity: number;
  selectedKey?: string | null;
  onSelect: (key: string) => void;
}) {
  const cells = Math.min(capacity, MAX_SIDE * MAX_SIDE);
  const cols = Math.min(MAX_SIDE, Math.ceil(Math.sqrt(cells)));
  const cellPx = Math.min(MAX_CELL_PX, Math.floor(GRID_PX / cols));
  const hidden = Math.max(0, entries.length - cells);

  return (
    <div className="cache-grid-wrap">
      <div
        className="cache-grid"
        role="group"
        aria-label={`Cache slots, newest first: ${entries.length} of ${capacity} in use`}
        style={{ "--cols": cols, "--cell": `${cellPx}px` } as React.CSSProperties}
      >
        {Array.from({ length: cells }, (_, cell) => {
          const entry = entries[cell];
          if (!entry) return <span key={`empty-${cell}`} className="cache-cell empty" aria-hidden="true" />;
          const label = `${entry.key.slice(0, 12)} · ${fmtTtl(entry.ttl_remaining_ms)} left · ${fmtBytes(entry.size_bytes)}`;
          return (
            <button
              type="button"
              key={entry.key}
              className={`cache-cell filled${selectedKey === entry.key ? " selected" : ""}`}
              style={{ background: ttlColor(ttlFraction(entry)) }}
              aria-label={label}
              aria-pressed={selectedKey === entry.key}
              title={label}
              onClick={() => onSelect(entry.key)}
            />
          );
        })}
      </div>
      <div className="cache-legend muted" aria-hidden="true">
        <span>
          TTL: 100% <i className="cache-ramp" style={{ background: RAMP }} /> 0%
        </span>
      </div>
      {capacity > cells && <p className="muted">Showing the first {cells} of {capacity} slots.</p>}
      {hidden > 0 && <p className="muted">{hidden} entries do not fit in the grid.</p>}
    </div>
  );
}
