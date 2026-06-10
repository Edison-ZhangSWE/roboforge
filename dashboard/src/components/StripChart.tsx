import { useEffect, useRef } from "react";

export interface Series {
  label: string;
  color: string;
  points: { t: number; v: number }[];
}

interface Props {
  title: string;
  series: Series[];
  height?: number;
  unit?: string;
  windowSeconds?: number;
}

/**
 * Zero-dependency canvas strip chart tuned for streaming telemetry: re-renders the
 * whole window each UI tick (cheap at <2k points), autoscales the y-axis, and is
 * devicePixelRatio-aware so lines stay crisp on hi-DPI displays.
 */
export function StripChart({ title, series, height = 180, unit = "", windowSeconds = 20 }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;

    const dpr = window.devicePixelRatio || 1;
    const width = wrap.clientWidth;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const pad = { left: 44, right: 10, top: 8, bottom: 18 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const allPoints = series.flatMap((s) => s.points);
    const tMax = allPoints.length ? Math.max(...allPoints.map((p) => p.t)) : 0;
    const tMin = tMax - windowSeconds;
    const visible = series.map((s) => s.points.filter((p) => p.t >= tMin));
    const values = visible.flat().map((p) => p.v);
    let vMin = values.length ? Math.min(...values) : -1;
    let vMax = values.length ? Math.max(...values) : 1;
    if (vMax - vMin < 1e-6) {
      vMin -= 0.5;
      vMax += 0.5;
    }
    const margin = (vMax - vMin) * 0.12;
    vMin -= margin;
    vMax += margin;

    const x = (t: number) => pad.left + ((t - tMin) / windowSeconds) * plotW;
    const y = (v: number) => pad.top + (1 - (v - vMin) / (vMax - vMin)) * plotH;

    // Grid + y-axis labels.
    ctx.strokeStyle = "#26302a";
    ctx.fillStyle = "#5d6b62";
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.lineWidth = 1;
    const gridLines = 4;
    for (let i = 0; i <= gridLines; i++) {
      const v = vMin + ((vMax - vMin) * i) / gridLines;
      const yy = y(v);
      ctx.beginPath();
      ctx.moveTo(pad.left, yy);
      ctx.lineTo(width - pad.right, yy);
      ctx.stroke();
      ctx.fillText(v.toFixed(2), 4, yy + 3);
    }

    for (const [i, s] of series.entries()) {
      const pts = visible[i];
      if (pts.length < 2) continue;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(x(pts[0].t), y(pts[0].v));
      for (const p of pts.slice(1)) ctx.lineTo(x(p.t), y(p.v));
      ctx.stroke();
    }
  });

  return (
    <div className="chart-card" ref={wrapRef}>
      <div className="chart-head">
        <span className="chart-title">
          {title}
          {unit ? <span className="chart-unit"> ({unit})</span> : null}
        </span>
        <span className="chart-legend">
          {series.map((s) => (
            <span key={s.label} className="legend-item">
              <span className="legend-swatch" style={{ background: s.color }} />
              {s.label}
            </span>
          ))}
        </span>
      </div>
      <canvas ref={canvasRef} />
    </div>
  );
}
