"use client";
import { useEffect, useRef, useState } from "react";

/** Two-step confirm for a destructive button: the first press arms it, a later press confirms. */
export function useArm(timeoutMs = 4000, guardMs = 400) {
  const [armed, setArmed] = useState(false);
  const armedAt = useRef(0);

  useEffect(() => {
    if (!armed) return;
    const timer = setTimeout(() => setArmed(false), timeoutMs);
    return () => clearTimeout(timer);
  }, [armed, timeoutMs]);

  return {
    armed,
    /** True when this press confirms. A second press inside `guardMs` (a double-click) does not. */
    press(): boolean {
      if (!armed) {
        armedAt.current = Date.now();
        setArmed(true);
        return false;
      }
      if (Date.now() - armedAt.current < guardMs) return false;
      setArmed(false);
      return true;
    },
    disarm: () => setArmed(false),
  };
}
