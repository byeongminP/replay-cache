export function Unreachable({ stale, what = "ReplayCache" }: { stale: boolean; what?: string }) {
  return (
    <div className="banner banner-bad" role="alert">
      <strong>{what} is unreachable.</strong> {stale ? "Showing the last data received. " : ""}If you just pressed kill
      -9, it restarts on its own; otherwise check <code>docker compose ps</code>.
    </div>
  );
}
