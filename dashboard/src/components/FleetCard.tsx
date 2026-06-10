import type { RobotStatus, TelemetryFrame } from "../types";

interface Props {
  robotId: string;
  frame: TelemetryFrame | undefined;
  selected: boolean;
  faultKinds: string[];
  onSelect: () => void;
  onInjectFault: (kind: string) => void;
  onClearFaults: () => void;
}

const STATUS_COLOR: Record<RobotStatus, string> = {
  nominal: "#76b900",
  warning: "#f0b429",
  fault: "#e5484d",
};

export function FleetCard({
  robotId,
  frame,
  selected,
  faultKinds,
  onSelect,
  onInjectFault,
  onClearFaults,
}: Props) {
  const status: RobotStatus = frame?.status ?? "nominal";
  const battery = frame?.battery_pct ?? 0;
  const maxTemp = frame ? Math.max(...frame.joints.temperatures) : 0;

  return (
    <div className={`fleet-card${selected ? " selected" : ""}`} onClick={onSelect}>
      <div className="fleet-card-head">
        <span className="status-dot" style={{ background: STATUS_COLOR[status] }} />
        <span className="fleet-id">{robotId}</span>
        <span className={`status-label status-${status}`}>{status}</span>
      </div>
      <div className="fleet-metrics">
        <div className="metric">
          <span className="metric-label">battery</span>
          <div className="battery-bar">
            <div
              className="battery-fill"
              style={{
                width: `${battery}%`,
                background: battery < 20 ? "#e5484d" : "#76b900",
              }}
            />
          </div>
          <span className="metric-value">{battery.toFixed(1)}%</span>
        </div>
        <div className="metric">
          <span className="metric-label">max motor temp</span>
          <span className="metric-value">{maxTemp.toFixed(1)}°C</span>
        </div>
        {frame && frame.active_faults.length > 0 && (
          <div className="fault-tags">
            {frame.active_faults.map((f) => (
              <span key={f} className="fault-tag">
                {f}
              </span>
            ))}
          </div>
        )}
      </div>
      <div className="fleet-actions" onClick={(e) => e.stopPropagation()}>
        <select
          defaultValue=""
          onChange={(e) => {
            if (e.target.value) onInjectFault(e.target.value);
            e.target.value = "";
          }}
        >
          <option value="" disabled>
            inject fault…
          </option>
          {faultKinds.map((k) => (
            <option key={k} value={k}>
              {k}
            </option>
          ))}
        </select>
        <button onClick={onClearFaults}>clear</button>
      </div>
    </div>
  );
}
