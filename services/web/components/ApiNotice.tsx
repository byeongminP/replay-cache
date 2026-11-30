import { ApiError } from "../lib/api.ts";
import { FixtureAction } from "./FixtureAction.tsx";

const DEFAULT_REPLAY_HINT = (
  <>
    Load the recorded fixture, or run in <strong>auto</strong> mode with a Gemini key configured.
    <FixtureAction />
  </>
);

export function ApiNotice({ error, replayHint = DEFAULT_REPLAY_HINT }: { error: unknown; replayHint?: React.ReactNode }) {
  if (error instanceof ApiError && error.status === 412) {
    return (
      <div className="banner banner-note" role="alert">
        <strong>Replay miss.</strong> Replay mode only serves requests that were recorded, and this exact request was
        not. {replayHint}
      </div>
    );
  }
  if (error instanceof ApiError && error.status === 409) {
    return (
      <div className="banner banner-note" role="alert">
        {error.detail ?? "The request conflicts with the current state."}
      </div>
    );
  }
  if (error instanceof ApiError && error.code === "permission_violation") {
    return (
      <div className="banner banner-bad" role="alert">
        <strong>Permission violation.</strong> {error.detail} This is a hard failure; no result is shown.
      </div>
    );
  }
  if (error instanceof ApiError) {
    return (
      <div className="banner banner-bad" role="alert">
        <strong>The workbench returned HTTP {error.status}.</strong> {error.detail ?? error.message}
        {error.status >= 500 && <> Check <code>docker compose logs workbench</code>.</>}
      </div>
    );
  }
  return (
    <div className="banner banner-bad" role="alert">
      <strong>The workbench is unreachable.</strong> Check <code>docker compose ps</code>.
    </div>
  );
}
