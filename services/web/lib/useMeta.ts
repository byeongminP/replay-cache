"use client";
import { useEffect, useState } from "react";
import { DEFAULT_MODEL, getMeta } from "./api.ts";
import type { Meta } from "./types.ts";

/** Fetched once; null until loaded or if the workbench is down. */
export function useMeta(): Meta | null {
  const [meta, setMeta] = useState<Meta | null>(null);
  useEffect(() => {
    let alive = true;
    getMeta().then((m) => alive && setMeta(m), () => undefined);
    return () => {
      alive = false;
    };
  }, []);
  return meta;
}

export const genModelOf = (meta: Meta | null) => meta?.gen_model ?? DEFAULT_MODEL;
