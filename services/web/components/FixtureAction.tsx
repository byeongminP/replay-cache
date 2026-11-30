"use client";
import { useRef, useState } from "react";
import { getStats, loadFixture, reasonOf } from "../lib/api.ts";
import { useArm } from "../lib/useArm.ts";

export function fixtureFailure(e: unknown): string {
  return `Could not load the fixture: ${reasonOf(e)}`;
}

/** Replaces the cache with the recorded fixture, then calls `onLoaded`. Asks first if the cache holds entries. */
export function FixtureAction({
  label = "Load fixture",
  doneText = "Loaded.",
  onLoaded,
  disabled = false,
}: {
  label?: string;
  doneText?: string;
  onLoaded?: () => void | Promise<void>;
  disabled?: boolean;
}) {
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const [done, setDone] = useState(false);
  const arm = useArm();
  const pressing = useRef(false); // `busy` only turns on after the size check, so a double-click needs this

  async function run() {
    setBusy(true);
    setFailure(null);
    setDone(false);
    try {
      await loadFixture();
    } catch (e) {
      setFailure(fixtureFailure(e));
      setBusy(false);
      return;
    }
    setBusy(false);
    setDone(true);
    await onLoaded?.();
  }

  async function click() {
    if (busy || pressing.current) return;
    pressing.current = true;
    try {
      if (!arm.armed) {
        const size = await getStats().then((s) => s.size, () => 1);
        if (size > 0) {
          arm.press();
          return;
        }
      } else if (!arm.press()) {
        return;
      }
      await run();
    } finally {
      pressing.current = false;
    }
  }

  return (
    <div className="fixture-action">
      <button
        type="button"
        className="secondary"
        disabled={busy || disabled}
        onClick={click}
        onBlur={arm.disarm}
        title={arm.armed ? "The cache holds entries; loading replaces them." : undefined}
      >
        {busy ? "Loading…" : arm.armed ? "Replace cache? Confirm" : label}
      </button>
      {failure && <span role="alert">{failure}</span>}
      {done && !failure && <span>{doneText}</span>}
    </div>
  );
}
