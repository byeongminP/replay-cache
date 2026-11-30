"use client";
import { useEffect, useRef, useState } from "react";

export interface Poll<T> {
  data: T | null; // last good value, kept across failures
  error: string | null;
  loading: boolean;
}

/** Polls `fn` every `ms` while the tab is visible. Never overlaps requests. */
export function usePoll<T>(fn: () => Promise<T>, ms = 1000): Poll<T> {
  const [state, setState] = useState<Poll<T>>({ data: null, error: null, loading: true });
  const fnRef = useRef(fn);
  fnRef.current = fn;

  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      if (!document.hidden) {
        try {
          const data = await fnRef.current();
          if (alive) setState({ data, error: null, loading: false });
        } catch (e) {
          if (alive) setState((s) => ({ ...s, error: e instanceof Error ? e.message : String(e), loading: false }));
        }
      }
      if (alive) timer = setTimeout(tick, ms);
    };
    tick();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [ms]);

  return state;
}
