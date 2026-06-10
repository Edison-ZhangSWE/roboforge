import { useEffect, useMemo, useState } from "react";
import { clearFaults, fetchMeta, injectFault } from "./api";
import { FleetCard } from "./components/FleetCard";
import { StripChart, type Series } from "./components/StripChart";
import type { ApiMeta } from "./types";
import { useTelemetry } from "./useTelemetry";

const PALETTE = ["#76b900", "#4cc2ff", "#f0b429", "#e5484d", "#b18aff", "#ff8a4c"];

const DEFAULT_JOINTS = ["left_hip_pitch", "right_hip_pitch", "left_knee_pitch", "right_knee_pitch"];

export default function App() {
  const { buffers, connection, fps } = useTelemetry();
  const [meta, setMeta] = useState<ApiMeta | null>(null);
  const [selectedRobot, setSelectedRobot] = useState<string | null>(null);
  const [selectedJoints, setSelectedJoints] = useState<string[]>(DEFAULT_JOINTS);

  useEffect(() => {
    fetchMeta().then(setMeta).catch(console.error);
  }, []);

  const robotIds = [...buffers.keys()].sort();
  const activeRobot = selectedRobot ?? robotIds[0] ?? null;
  const frames = activeRobot ? (buffers.get(activeRobot) ?? []) : [];
  const latest = frames.at(-1);

  const jointSeries: Series[] = useMemo(() => {
    if (!meta) return [];
    return selectedJoints.map((name, i) => {
      const idx = meta.joint_names.indexOf(name);
      return {
        label: name,
        color: PALETTE[i % PALETTE.length],
        points: frames.map((f) => ({ t: f.t, v: f.joints.positions[idx] })),
      };
    });
  }, [meta, selectedJoints, frames]);

  const imuSeries: Series[] = useMemo(
    () =>
      ["roll", "pitch", "yaw"].map((axis, i) => ({
        label: axis,
        color: PALETTE[i],
        points: frames.map((f) => ({ t: f.t, v: f.imu.orientation_rpy[i] })),
      })),
    [frames],
  );

  const tempSeries: Series[] = useMemo(
    () => [
      {
        label: "max motor temp",
        color: "#f0b429",
        points: frames.map((f) => ({ t: f.t, v: Math.max(...f.joints.temperatures) })),
      },
      {
        label: "battery %",
        color: "#76b900",
        points: frames.map((f) => ({ t: f.t, v: f.battery_pct })),
      },
    ],
    [frames],
  );

  const toggleJoint = (name: string) => {
    setSelectedJoints((cur) =>
      cur.includes(name) ? cur.filter((j) => j !== name) : [...cur, name].slice(-6),
    );
  };

  return (
    <div className="app">
      <header className="topbar">
        <h1>
          robo<span className="accent">forge</span>
        </h1>
        <span className="topbar-sub">fleet operations</span>
        <div className="topbar-right">
          <span className="fps">{fps} frames/s</span>
          <span className={`conn conn-${connection}`}>
            <span className="conn-dot" />
            {connection}
          </span>
        </div>
      </header>

      <div className="layout">
        <aside className="sidebar">
          <h2>fleet ({robotIds.length})</h2>
          {robotIds.length === 0 && <p className="hint">waiting for telemetry…</p>}
          {robotIds.map((id) => (
            <FleetCard
              key={id}
              robotId={id}
              frame={buffers.get(id)?.at(-1)}
              selected={id === activeRobot}
              faultKinds={meta?.fault_kinds ?? []}
              onSelect={() => setSelectedRobot(id)}
              onInjectFault={(kind) => injectFault(id, kind)}
              onClearFaults={() => clearFaults(id)}
            />
          ))}
        </aside>

        <main className="main">
          {activeRobot && latest ? (
            <>
              <div className="robot-header">
                <h2>{activeRobot}</h2>
                <span className="robot-stat">t = {latest.t.toFixed(1)}s</span>
                <span className="robot-stat">seq {latest.seq}</span>
                <span className="robot-stat">
                  contacts [{latest.foot_contacts.map((c) => (c ? "■" : "□")).join(" ")}]
                </span>
                <span className="robot-stat">{latest.battery_voltage.toFixed(1)} V</span>
              </div>

              <div className="joint-picker">
                {(meta?.joint_names ?? []).map((name) => (
                  <button
                    key={name}
                    className={`chip${selectedJoints.includes(name) ? " chip-on" : ""}`}
                    onClick={() => toggleJoint(name)}
                  >
                    {name}
                  </button>
                ))}
              </div>

              <StripChart title="joint positions" unit="rad" series={jointSeries} height={220} />
              <div className="chart-row">
                <StripChart title="imu orientation" unit="rad" series={imuSeries} height={170} />
                <StripChart title="health" series={tempSeries} height={170} />
              </div>
            </>
          ) : (
            <p className="hint">no robot selected</p>
          )}
        </main>
      </div>
    </div>
  );
}
