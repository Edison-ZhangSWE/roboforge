import type { ApiMeta, FleetEntry } from "./types";

export async function fetchMeta(): Promise<ApiMeta> {
  const res = await fetch("/api/meta");
  if (!res.ok) throw new Error(`GET /api/meta -> ${res.status}`);
  return res.json();
}

export async function fetchFleet(): Promise<FleetEntry[]> {
  const res = await fetch("/api/fleet");
  if (!res.ok) throw new Error(`GET /api/fleet -> ${res.status}`);
  return res.json();
}

export async function injectFault(robotId: string, kind: string): Promise<void> {
  await fetch(`/api/robots/${robotId}/faults/${kind}`, { method: "POST" });
}

export async function clearFaults(robotId: string): Promise<void> {
  await fetch(`/api/robots/${robotId}/faults`, { method: "DELETE" });
}
