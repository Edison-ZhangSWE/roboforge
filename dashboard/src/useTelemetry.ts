import { useEffect, useRef, useState } from "react";
import type { ConnectionState, TelemetryFrame } from "./types";

const BUFFER_SECONDS = 30;
const MAX_FRAMES = 1024;

/**
 * WebSocket telemetry client with automatic reconnect.
 *
 * Frames are accumulated into per-robot ring buffers held in a ref so the socket can
 * run at full stream rate without triggering a React render per frame; consumers
 * re-render on a fixed 10 Hz UI tick instead.
 */
export function useTelemetry() {
  const buffers = useRef<Map<string, TelemetryFrame[]>>(new Map());
  const frameCount = useRef(0);
  const [connection, setConnection] = useState<ConnectionState>("connecting");
  const [fps, setFps] = useState(0);
  const [, setTick] = useState(0);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let retryDelay = 500;
    let closed = false;
    let reconnectTimer: number | undefined;

    const connect = () => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${location.host}/ws/telemetry`);
      ws.onopen = () => {
        retryDelay = 500;
        setConnection("live");
      };
      ws.onmessage = (event) => {
        const frame = JSON.parse(event.data) as TelemetryFrame;
        frameCount.current += 1;
        const buf = buffers.current.get(frame.robot_id) ?? [];
        buf.push(frame);
        const cutoff = frame.t - BUFFER_SECONDS;
        while (buf.length > MAX_FRAMES || (buf.length > 0 && buf[0].t < cutoff)) {
          buf.shift();
        }
        buffers.current.set(frame.robot_id, buf);
      };
      ws.onclose = () => {
        if (closed) return;
        setConnection("reconnecting");
        reconnectTimer = window.setTimeout(connect, retryDelay);
        retryDelay = Math.min(retryDelay * 2, 8000);
      };
    };
    connect();

    const uiTick = window.setInterval(() => setTick((t) => t + 1), 100);
    const fpsTick = window.setInterval(() => {
      setFps(frameCount.current);
      frameCount.current = 0;
    }, 1000);

    return () => {
      closed = true;
      window.clearTimeout(reconnectTimer);
      window.clearInterval(uiTick);
      window.clearInterval(fpsTick);
      ws?.close();
    };
  }, []);

  return { buffers: buffers.current, connection, fps };
}
