export type RobotStatus = "nominal" | "warning" | "fault";

export interface JointTelemetry {
  positions: number[];
  velocities: number[];
  torques: number[];
  temperatures: number[];
}

export interface IMUReading {
  orientation_rpy: number[];
  angular_velocity: number[];
  linear_acceleration: number[];
}

export interface TelemetryFrame {
  robot_id: string;
  seq: number;
  t: number;
  status: RobotStatus;
  active_faults: string[];
  joints: JointTelemetry;
  imu: IMUReading;
  foot_contacts: [boolean, boolean];
  battery_pct: number;
  battery_voltage: number;
  gait_phase: number;
}

export interface ApiMeta {
  joint_names: string[];
  control_hz: number;
  stream_hz: number;
  fault_kinds: string[];
}

export interface FleetEntry {
  robot_id: string;
  status: RobotStatus;
  battery_pct: number;
  active_faults: string[];
  uptime_s: number;
}

export type ConnectionState = "connecting" | "live" | "reconnecting";
