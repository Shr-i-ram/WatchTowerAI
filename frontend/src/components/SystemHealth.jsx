import React, { useState, useEffect } from 'react';
import {
  IconActivity,
  IconCpu,
  IconVideo,
  IconDatabase,
  IconShield,
  IconCheckCircle,
  IconXCircle,
  IconRefresh,
} from './Icons';

export default function SystemHealth({ telemetry }) {
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);

  const fetchHealth = async () => {
    try {
      const res = await fetch('/api/health');
      if (res.ok) {
        const data = await res.json();
        setHealth(data);
      }
    } catch (e) {
      console.error('Failed to load system health', e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchHealth();
    const interval = setInterval(fetchHealth, 2500);
    return () => clearInterval(interval);
  }, []);

  if (loading && !health) {
    return (
      <div style={{ padding: '3rem', textAlign: 'center', color: 'var(--text-muted)' }}>
        Gathering system health telemetry...
      </div>
    );
  }

  const gpu = health?.hardware?.gpu || {};
  const cpu = health?.hardware?.cpu || {};
  const ram = health?.hardware?.ram || {};
  const storage = health?.storage || {};
  const dbSubsystem = health?.subsystems?.database || {};
  const emailSubsystem = health?.subsystems?.email_service || {};
  const engineInfo = health?.engine || {};
  const models = engineInfo?.models || {};
  const isVideoMode = engineInfo?.input_source === 'uploaded_video' || telemetry?.input_source === 'uploaded_video';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      {/* ── Top Summary Header ── */}
      <div
        className="card"
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '1rem 1.25rem',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem' }}>
          <div
            style={{
              background: '#0369a1',
              color: '#fff',
              padding: '0.65rem',
              borderRadius: '8px',
              display: 'flex',
            }}
          >
            <IconActivity size={24} />
          </div>
          <div>
            <h2 style={{ fontSize: '1.1rem', color: '#fff' }}>Operational Health & Telemetry</h2>
            <div style={{ fontSize: '0.8rem', color: 'var(--text-dim)', marginTop: '2px' }}>
              Real-time hardware status, AI model readiness, and subsystem diagnostics
            </div>
          </div>
        </div>

        <button onClick={fetchHealth} className="btn btn-secondary">
          <IconRefresh size={14} />
          <span>Refresh Metrics</span>
        </button>
      </div>

      {/* ── Grid: Hardware & Performance ── */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))',
          gap: '1.25rem',
        }}
      >
        {/* ── GPU Telemetry ── */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <IconCpu size={16} />
              <span>NVIDIA CUDA GPU</span>
            </div>
            <span className={`badge ${gpu.available ? 'badge-green' : 'badge-amber'}`}>
              {gpu.available ? 'CUDA ACTIVE' : 'CPU ONLY'}
            </span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
            <div>
              <div style={{ fontSize: '1.05rem', fontWeight: 600, color: '#fff' }}>
                {gpu.device_name || 'Hardware Not Detected'}
              </div>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-dim)', marginTop: '2px' }}>
                CUDA Version: {gpu.cuda_version || 'N/A'} • Devices: {gpu.device_count || 0}
              </div>
            </div>

            {gpu.available && gpu.total_mb ? (
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.35rem' }}>
                  <span style={{ color: 'var(--text-muted)' }}>VRAM Allocated</span>
                  <span className="font-mono" style={{ color: '#fff' }}>
                    {gpu.allocated_mb} MB / {gpu.total_mb} MB ({gpu.utilization_percent}%)
                  </span>
                </div>
                <div
                  style={{
                    width: '100%',
                    height: '8px',
                    background: '#1e293b',
                    borderRadius: '4px',
                    overflow: 'hidden',
                  }}
                >
                  <div
                    style={{
                      width: `${gpu.utilization_percent || 0}%`,
                      height: '100%',
                      background: 'var(--accent-blue)',
                    }}
                  />
                </div>
              </div>
            ) : null}
          </div>
        </div>

        {/* ── CPU & Memory ── */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <IconActivity size={16} />
              <span>Host CPU & Memory</span>
            </div>
            <span className="badge badge-blue">{cpu.cores || 0} CORES</span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            {/* CPU Gauge */}
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.35rem' }}>
                <span style={{ color: 'var(--text-muted)' }}>Host CPU Utilization</span>
                <span className="font-mono" style={{ color: '#fff' }}>
                  {cpu.usage_percent || 0}%
                </span>
              </div>
              <div style={{ width: '100%', height: '8px', background: '#1e293b', borderRadius: '4px', overflow: 'hidden' }}>
                <div
                  style={{
                    width: `${cpu.usage_percent || 0}%`,
                    height: '100%',
                    background: (cpu.usage_percent || 0) > 80 ? '#ef4444' : '#10b981',
                  }}
                />
              </div>
            </div>

            {/* RAM Gauge */}
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.35rem' }}>
                <span style={{ color: 'var(--text-muted)' }}>RAM Usage</span>
                <span className="font-mono" style={{ color: '#fff' }}>
                  {ram.used_gb || 0} GB / {ram.total_gb || 0} GB ({ram.percent || 0}%)
                </span>
              </div>
              <div style={{ width: '100%', height: '8px', background: '#1e293b', borderRadius: '4px', overflow: 'hidden' }}>
                <div
                  style={{
                    width: `${ram.percent || 0}%`,
                    height: '100%',
                    background: '#8b5cf6',
                  }}
                />
              </div>
            </div>
          </div>
        </div>

        {/* ── Input Source & Inference Performance ── */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <IconVideo size={16} />
              <span>{isVideoMode ? 'Video & Inference' : 'Camera & Inference'}</span>
            </div>
            <span
              className={`badge ${
                !engineInfo?.is_running
                  ? 'badge-gray'
                  : isVideoMode
                  ? engineInfo?.status === 'PAUSED'
                    ? 'badge-yellow'
                    : 'badge-blue'
                  : 'badge-green'
              }`}
            >
              {!engineInfo?.is_running
                ? 'STOPPED'
                : isVideoMode
                ? `VIDEO: ${engineInfo?.status || 'PROCESSING'}`
                : 'CAMERA: ONLINE'}
            </span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem', fontSize: '0.825rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.4rem' }}>
              <span style={{ color: 'var(--text-dim)' }}>Input Source</span>
              <span className={`badge ${isVideoMode ? 'badge-purple' : 'badge-green'}`} style={{ fontSize: '0.7rem' }}>
                {isVideoMode ? 'Uploaded Video' : 'Live Webcam'}
              </span>
            </div>

            {isVideoMode ? (
              <>
                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.4rem' }}>
                  <span style={{ color: 'var(--text-dim)' }}>Video File</span>
                  <span className="font-mono" style={{ color: '#fff', maxWidth: '180px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {telemetry?.video_info?.filename || 'video file'}
                  </span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.4rem' }}>
                  <span style={{ color: 'var(--text-dim)' }}>Processing FPS</span>
                  <span className="font-mono" style={{ color: '#fff', fontWeight: 600 }}>
                    {engineInfo?.fps || (telemetry?.fps ? telemetry.fps.toFixed(1) : '0.0')}
                  </span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.4rem' }}>
                  <span style={{ color: 'var(--text-dim)' }}>Native Video FPS</span>
                  <span className="font-mono" style={{ color: '#38bdf8' }}>
                    {engineInfo?.video_fps || telemetry?.video_info?.video_fps || 'N/A'} fps
                  </span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.4rem' }}>
                  <span style={{ color: 'var(--text-dim)' }}>Video Position</span>
                  <span className="font-mono" style={{ color: '#34d399' }}>
                    {telemetry?.video_info?.current_position_str || '00:00:00'} / {telemetry?.video_info?.total_duration_str || '00:00:00'}
                  </span>
                </div>
              </>
            ) : (
              <>
                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.4rem' }}>
                  <span style={{ color: 'var(--text-dim)' }}>Stream FPS</span>
                  <span className="font-mono" style={{ color: '#fff', fontWeight: 600 }}>
                    {telemetry?.fps ? telemetry.fps.toFixed(1) : '0.0'}
                  </span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.4rem' }}>
                  <span style={{ color: 'var(--text-dim)' }}>Resolution</span>
                  <span className="font-mono" style={{ color: '#fff' }}>
                    {telemetry?.camera?.resolution || '1280x720'}
                  </span>
                </div>
              </>
            )}

            <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.4rem' }}>
              <span style={{ color: 'var(--text-dim)' }}>Inference Latency</span>
              <span className="font-mono" style={{ color: '#fff', fontWeight: 600 }}>
                {telemetry?.latency_ms ? telemetry.latency_ms.toFixed(1) : '0.0'} ms/frame
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', paddingTop: '0.2rem' }}>
              <span style={{ color: 'var(--text-dim)' }}>Total Frames Processed</span>
              <span className="font-mono" style={{ color: '#38bdf8' }}>
                {telemetry?.stats?.frame_count || 0}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* ── AI Model Readiness Matrix ── */}
      <div className="card">
        <div className="card-header">
          <div className="card-title">
            <IconShield size={16} />
            <span>AI Model Pipeline Matrix</span>
          </div>
          <span className="badge badge-blue">5 STAGES</span>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1rem' }}>
          {[
            {
              name: 'Person Detector & BoT-SORT',
              model: 'YOLO11m (ultralytics)',
              stage: 'Stage 1 + 3',
              status: models.yolo_person || 'READY',
            },
            {
              name: 'Face Recognition',
              model: 'SCRFD + ArcFace (InsightFace)',
              stage: 'Stage 1',
              status: models.face_recognition || 'READY',
            },
            {
              name: 'Action Recognition',
              model: 'dronefreak/r3d-18-ucf101 (13 actions)',
              stage: 'Stage 2',
              status: models.action_recognition || 'READY',
            },
            {
              name: 'Prompt-free Object Detection',
              model: 'YOLOE-26L-Seg-PF (Native Vocabulary)',
              stage: 'Stage 4',
              status: models.yoloe_objects || 'READY',
            },
            {
              name: 'Spatial Metric Estimation',
              model: 'UniDepth V2 (lpiccinelli/vits14)',
              stage: 'Stage 5',
              status: models.unidepth_spatial || 'READY',
            },
          ].map((m, idx) => {
            const isReady = m.status === 'READY';
            return (
              <div
                key={idx}
                style={{
                  background: 'var(--bg-app)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: '6px',
                  padding: '0.85rem 1rem',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                }}
              >
                <div>
                  <div style={{ fontWeight: 600, color: '#fff', fontSize: '0.875rem' }}>{m.name}</div>
                  <div style={{ fontSize: '0.725rem', color: 'var(--text-dim)', marginTop: '2px' }}>
                    {m.stage} • {m.model}
                  </div>
                </div>

                <span className={`badge ${isReady ? 'badge-green' : 'badge-amber'}`}>
                  {isReady ? 'READY' : m.status}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* ── Subsystem Storage & Services ── */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))',
          gap: '1.25rem',
        }}
      >
        {/* SQLite Database */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <IconDatabase size={16} />
              <span>Incident Database</span>
            </div>
            <span className="badge badge-green">{dbSubsystem.status}</span>
          </div>

          <div style={{ fontSize: '0.825rem', color: '#cbd5e1', lineHeight: 1.6 }}>
            <div>
              Engine: <strong>SQLite 3 (WAL mode)</strong>
            </div>
            <div className="font-mono" style={{ fontSize: '0.75rem', color: 'var(--text-dim)', marginTop: '2px' }}>
              Path: {dbSubsystem.path}
            </div>
            <div style={{ marginTop: '0.5rem', display: 'flex', gap: '1rem' }}>
              <span>
                Total Incidents: <strong style={{ color: '#fff' }}>{dbSubsystem.total_incidents}</strong>
              </span>
              <span>
                Today: <strong style={{ color: '#38bdf8' }}>{dbSubsystem.today_incidents}</strong>
              </span>
            </div>
          </div>
        </div>

        {/* Evidence Disk Storage */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <IconVideo size={16} />
              <span>Evidence Storage</span>
            </div>
            <span className="badge badge-green">{storage.status}</span>
          </div>

          <div style={{ fontSize: '0.825rem', color: '#cbd5e1', lineHeight: 1.6 }}>
            <div>
              Total MP4 Clips: <strong>{storage.total_evidence_files || 0}</strong> ({storage.evidence_size_mb || 0} MB)
            </div>
            <div style={{ marginTop: '0.5rem', display: 'flex', gap: '1rem' }}>
              <span>
                Free Disk Space: <strong style={{ color: '#34d399' }}>{storage.free_disk_gb || 0} GB</strong>
              </span>
              <span>
                Total Disk: <strong style={{ color: '#94a3b8' }}>{storage.total_disk_gb || 0} GB</strong>
              </span>
            </div>
          </div>
        </div>

        {/* Email Notification Service */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <IconActivity size={16} />
              <span>Email Delivery</span>
            </div>
            <span className={`badge ${emailSubsystem.status === 'CONFIGURED' ? 'badge-green' : 'badge-gray'}`}>
              {emailSubsystem.status}
            </span>
          </div>

          <div style={{ fontSize: '0.825rem', color: '#cbd5e1', lineHeight: 1.6 }}>
            <div>
              Provider: <strong>{emailSubsystem.provider}</strong>
            </div>
            <div>
              Recipient:{' '}
              <strong>{emailSubsystem.recipient || 'Not set in .env (logging locally)'}</strong>
            </div>
            <div style={{ fontSize: '0.725rem', color: 'var(--text-dim)', marginTop: '0.35rem' }}>
              Attachments supported up to 20 MB (.mp4 evidence clips)
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
