import React, { useState } from 'react';
import {
  IconVideo,
  IconAlertTriangle,
  IconShield,
  IconUser,
  IconBox,
  IconMaximize,
  IconCamera,
  IconActivity,
  IconClock,
  IconCheckCircle,
} from './Icons';

export default function LiveMonitor({
  telemetry,
  monitoringActive,
  onStartMonitoring,
  onViewIncident,
  recentIncidents = [],
}) {
  const [fullscreen, setFullscreen] = useState(false);

  const toggleFullscreen = () => {
    const el = document.getElementById('cctv-video-viewport');
    if (!el) return;
    if (!document.fullscreenElement) {
      el.requestFullscreen().catch(() => {});
      setFullscreen(true);
    } else {
      document.exitFullscreen().catch(() => {});
      setFullscreen(false);
    }
  };

  const takeSnapshot = () => {
    window.open('/api/stream/snapshot', '_blank');
  };

  const activeAlert = telemetry?.active_alert;
  const action = telemetry?.action || { name: 'Stand', confidence: 0.0, status: 'NORMAL' };
  const persons = telemetry?.persons || [];
  const objects = telemetry?.objects || [];
  const fps = telemetry?.fps || 0.0;
  const latency = telemetry?.latency_ms || 0.0;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      {/* ── Top Alert Banner (Only when active alert exists) ── */}
      {activeAlert ? (
        <div
          style={{
            background: 'linear-gradient(90deg, rgba(239, 68, 68, 0.2) 0%, rgba(185, 28, 28, 0.25) 100%)',
            border: '1px solid #ef4444',
            borderRadius: '8px',
            padding: '0.85rem 1.25rem',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            boxShadow: '0 0 20px rgba(239, 68, 68, 0.25)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem' }}>
            <div
              style={{
                background: '#ef4444',
                color: '#fff',
                padding: '0.5rem',
                borderRadius: '6px',
                display: 'flex',
              }}
            >
              <IconAlertTriangle size={24} />
            </div>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <span style={{ fontWeight: 800, fontSize: '1rem', color: '#f87171', letterSpacing: '0.04em' }}>
                  OBJECT SUSPICION ALERT
                </span>
                <span className="badge badge-red">
                  <span className="pulse-indicator" /> ACTIVE
                </span>
              </div>
              <div style={{ fontSize: '0.825rem', color: '#fca5a5', marginTop: '2px' }}>
                Confirmed threat item(s):{' '}
                <strong>{(activeAlert.labels || []).join(', ').toUpperCase()}</strong>
                {activeAlert.event_id && (
                  <span style={{ marginLeft: '12px', color: '#cbd5e1' }}>
                    Incident ID: <span className="font-mono">{activeAlert.event_id}</span>
                  </span>
                )}
              </div>
            </div>
          </div>
          {typeof activeAlert.duration_seconds === 'number' && (
            <div className="font-mono" style={{ textAlign: 'right' }}>
              <div style={{ fontSize: '0.7rem', color: '#fca5a5', textTransform: 'uppercase' }}>
                Active Duration
              </div>
              <div style={{ fontSize: '1.25rem', fontWeight: 700, color: '#fee2e2' }}>
                {activeAlert.duration_seconds.toFixed(1)}s
              </div>
            </div>
          )}
        </div>
      ) : null}

      {/* ── Main Monitoring Grid ── */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'minmax(0, 1.8fr) minmax(360px, 1fr)',
          gap: '1.25rem',
          alignItems: 'start',
        }}
      >
        {/* ── Left Column: Live Camera Viewport ── */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div
            id="cctv-video-viewport"
            className="card"
            style={{
              padding: 0,
              overflow: 'hidden',
              background: '#040608',
              position: 'relative',
              borderRadius: '8px',
              border: '1px solid var(--border-medium)',
              boxShadow: '0 8px 24px rgba(0,0,0,0.5)',
            }}
          >
            {/* Viewport Top Bar / Overlay */}
            <div
              style={{
                position: 'absolute',
                top: 0,
                left: 0,
                right: 0,
                padding: '0.6rem 0.85rem',
                background: 'linear-gradient(180deg, rgba(0,0,0,0.85) 0%, rgba(0,0,0,0) 100%)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                zIndex: 10,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
                <span
                  className="font-mono"
                  style={{
                    background: 'rgba(0, 0, 0, 0.75)',
                    padding: '2px 8px',
                    borderRadius: '4px',
                    fontSize: '0.75rem',
                    border: '1px solid #334155',
                    color: '#94a3b8',
                  }}
                >
                  CAM-01 • WEBCAM 0
                </span>
                <span
                  className="font-mono"
                  style={{
                    background: 'rgba(0, 0, 0, 0.75)',
                    padding: '2px 8px',
                    borderRadius: '4px',
                    fontSize: '0.75rem',
                    border: '1px solid #334155',
                    color: monitoringActive ? '#38bdf8' : '#64748b',
                  }}
                >
                  {telemetry?.camera?.resolution || '1280x720'}
                </span>
              </div>

              {/* Viewport Controls */}
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                <button
                  onClick={takeSnapshot}
                  title="Capture snapshot"
                  className="btn btn-secondary btn-sm"
                  style={{ padding: '3px 8px' }}
                >
                  <IconCamera size={14} />
                  <span>Snapshot</span>
                </button>
                <button
                  onClick={toggleFullscreen}
                  title="Toggle Fullscreen"
                  className="btn btn-secondary btn-sm"
                  style={{ padding: '3px 8px' }}
                >
                  <IconMaximize size={14} />
                </button>
              </div>
            </div>

            {/* Video Container (16:9 aspect) */}
            <div
              style={{
                position: 'relative',
                width: '100%',
                paddingTop: '56.25%', // 16:9
                background: '#040608',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              {monitoringActive ? (
                <img
                  src="/api/stream/video"
                  alt="CCTV Live Feed"
                  style={{
                    position: 'absolute',
                    top: 0,
                    left: 0,
                    width: '100%',
                    height: '100%',
                    objectFit: 'contain',
                  }}
                  onError={(e) => {
                    // Prevent image loop errors
                  }}
                />
              ) : (
                <div
                  style={{
                    position: 'absolute',
                    top: 0,
                    left: 0,
                    width: '100%',
                    height: '100%',
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: '1rem',
                    background: '#090d14',
                  }}
                >
                  <div
                    style={{
                      background: '#161e2e',
                      padding: '1rem',
                      borderRadius: '50%',
                      color: '#475569',
                    }}
                  >
                    <IconVideo size={36} />
                  </div>
                  <div style={{ textAlign: 'center' }}>
                    <div style={{ fontWeight: 600, fontSize: '1rem', color: '#e2e8f0' }}>
                      Camera Monitoring Idle
                    </div>
                    <div style={{ color: '#64748b', fontSize: '0.8rem', marginTop: '4px' }}>
                      Click below to initialize AI models and start live CCTV feed
                    </div>
                  </div>
                  <button onClick={onStartMonitoring} className="btn btn-success">
                    <IconVideo size={16} />
                    <span>Start Monitoring</span>
                  </button>
                </div>
              )}
            </div>

            {/* Viewport Bottom Telemetry Bar */}
            <div
              className="font-mono"
              style={{
                padding: '0.5rem 0.85rem',
                background: '#0b0f17',
                borderTop: '1px solid var(--border-subtle)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                fontSize: '0.75rem',
                color: '#94a3b8',
              }}
            >
              <div style={{ display: 'flex', gap: '1rem' }}>
                <span>
                  STREAM FPS: <strong style={{ color: '#fff' }}>{fps.toFixed(1)}</strong>
                </span>
                <span>
                  LATENCY: <strong style={{ color: '#fff' }}>{latency.toFixed(1)} ms</strong>
                </span>
                <span>
                  FRAMES: <strong style={{ color: '#fff' }}>{telemetry?.stats?.frame_count || 0}</strong>
                </span>
              </div>
              <div style={{ display: 'flex', gap: '0.75rem' }}>
                <span>
                  TRACKS: <strong style={{ color: '#38bdf8' }}>{telemetry?.stats?.active_tracks || 0}</strong>
                </span>
                <span>
                  PERSONS: <strong style={{ color: '#34d399' }}>{telemetry?.stats?.num_persons || 0}</strong>
                </span>
              </div>
            </div>
          </div>

          {/* ── Recent Finalized Incidents Mini-Bar ── */}
          <div className="card" style={{ padding: '0.85rem 1rem' }}>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                marginBottom: '0.5rem',
              }}
            >
              <div className="card-title">
                <IconClock size={16} />
                <span>Recent Suspicious Events</span>
              </div>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
                Auto-saved to persistent database
              </span>
            </div>

            {recentIncidents.length === 0 ? (
              <div
                style={{
                  padding: '1rem',
                  textAlign: 'center',
                  color: 'var(--text-dim)',
                  fontSize: '0.8rem',
                }}
              >
                No suspicious events recorded yet today.
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem' }}>
                {recentIncidents.slice(0, 3).map((inc) => (
                  <div
                    key={inc.incident_id}
                    onClick={() => onViewIncident(inc)}
                    style={{
                      background: 'var(--bg-app)',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: '6px',
                      padding: '0.55rem 0.85rem',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      cursor: 'pointer',
                      transition: 'border-color 0.15s ease',
                    }}
                    onMouseEnter={(e) => (e.currentTarget.style.borderColor = 'var(--border-medium)')}
                    onMouseLeave={(e) => (e.currentTarget.style.borderColor = 'var(--border-subtle)')}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
                      <span className="badge badge-red" style={{ fontSize: '0.675rem' }}>
                        {(inc.suspicious_objects || []).join(', ') || 'THREAT'}
                      </span>
                      <span className="font-mono" style={{ fontSize: '0.8rem', color: '#cbd5e1' }}>
                        {inc.incident_id}
                      </span>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                      <span>Duration: {inc.duration_seconds}s</span>
                      <span style={{ color: '#38bdf8' }}>View Details →</span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* ── Right Column: Telemetry & Live Detections Panels ── */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          {/* ── Panel 1: Current Scene Action ── */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <IconActivity size={16} />
                <span>Current Scene Action</span>
              </div>
              <span
                className={`badge ${
                  action.status === 'SUSPICIOUS' ? 'badge-red' : 'badge-green'
                }`}
              >
                {action.status}
              </span>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.75rem' }}>
              <div>
                <div style={{ fontSize: '1.4rem', fontWeight: 700, color: '#fff' }}>
                  {action.name}
                </div>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-dim)', marginTop: '2px' }}>
                  Top-1 action prediction (dronefreak/r3d-18-ucf101)
                </div>
              </div>
              <div className="font-mono" style={{ textAlign: 'right' }}>
                <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)' }}>CONFIDENCE</div>
                <div style={{ fontSize: '1.1rem', fontWeight: 600, color: '#38bdf8' }}>
                  {(action.confidence * 100).toFixed(1)}%
                </div>
              </div>
            </div>

            {/* Confidence Bar */}
            <div
              style={{
                width: '100%',
                height: '6px',
                background: '#1e293b',
                borderRadius: '3px',
                overflow: 'hidden',
                marginBottom: '0.75rem',
              }}
            >
              <div
                style={{
                  width: `${Math.min(100, Math.max(0, action.confidence * 100))}%`,
                  height: '100%',
                  background: action.status === 'SUSPICIOUS' ? '#ef4444' : '#10b981',
                  transition: 'width 0.3s ease',
                }}
              />
            </div>

            <p style={{ fontSize: '0.7rem', color: 'var(--text-dim)', fontStyle: 'italic' }}>
              Note: Scene action suspicion is displayed for situational awareness only and does NOT trigger incident emails or evidence events.
            </p>
          </div>

          {/* ── Panel 2: Live Tracked Persons ── */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <IconUser size={16} />
                <span>Tracked Individuals ({persons.length})</span>
              </div>
              <span className="badge badge-blue">BoT-SORT + ArcFace</span>
            </div>

            {persons.length === 0 ? (
              <div style={{ color: 'var(--text-dim)', fontSize: '0.8rem', padding: '0.5rem 0' }}>
                No individuals currently in camera view.
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                {persons.map((p) => {
                  const isKnown = p.identity && p.identity !== 'UNKNOWN';
                  return (
                    <div
                      key={p.track_id}
                      style={{
                        background: 'var(--bg-app)',
                        border: '1px solid var(--border-subtle)',
                        borderRadius: '6px',
                        padding: '0.5rem 0.75rem',
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                          <span
                            className="badge font-mono"
                            style={{
                              background: '#1e293b',
                              color: '#94a3b8',
                              padding: '1px 6px',
                              fontSize: '0.7rem',
                            }}
                          >
                            #{p.track_id}
                          </span>
                          <span
                            style={{
                              fontWeight: 600,
                              color: isKnown ? '#34d399' : '#f87171',
                              fontSize: '0.875rem',
                            }}
                          >
                            {p.identity}
                          </span>
                        </div>
                        <span className="font-mono" style={{ fontSize: '0.75rem', color: '#94a3b8' }}>
                          {(p.similarity * 100).toFixed(1)}% match
                        </span>
                      </div>

                      {/* Spatial estimation if available */}
                      {p.distance_m !== null && (
                        <div
                          className="font-mono"
                          style={{
                            fontSize: '0.725rem',
                            color: '#94a3b8',
                            marginTop: '0.35rem',
                            paddingTop: '0.35rem',
                            borderTop: '1px dashed #1e293b',
                            display: 'flex',
                            justifyContent: 'space-between',
                          }}
                        >
                          <span>Distance: <strong style={{ color: '#38bdf8' }}>{p.distance_m} m</strong></span>
                          {p.height_m && p.width_m && (
                            <span>Size: ~{p.height_m}m H × ~{p.width_m}m W</span>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* ── Panel 3: Live Detected Objects (YOLOE) ── */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <IconBox size={16} />
                <span>Detected Objects ({objects.length})</span>
              </div>
              <span className="badge badge-blue">YOLOE-26L-Seg-PF</span>
            </div>

            {objects.length === 0 ? (
              <div style={{ color: 'var(--text-dim)', fontSize: '0.8rem', padding: '0.5rem 0' }}>
                No objects detected in current cycle.
              </div>
            ) : (
              <div
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '0.45rem',
                  maxHeight: '220px',
                  overflowY: 'auto',
                }}
              >
                {objects.map((obj, i) => (
                  <div
                    key={i}
                    style={{
                      background: obj.is_suspicious ? 'rgba(239, 68, 68, 0.1)' : 'var(--bg-app)',
                      border: '1px solid',
                      borderColor: obj.is_suspicious ? 'rgba(239, 68, 68, 0.35)' : 'var(--border-subtle)',
                      borderRadius: '6px',
                      padding: '0.45rem 0.75rem',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <span
                        style={{
                          fontWeight: obj.is_suspicious ? 700 : 500,
                          color: obj.is_suspicious ? '#f87171' : '#e2e8f0',
                          textTransform: 'capitalize',
                        }}
                      >
                        {obj.label}
                      </span>
                      {obj.is_suspicious && (
                        <span className="badge badge-red" style={{ fontSize: '0.65rem', padding: '1px 5px' }}>
                          SUSPICIOUS
                        </span>
                      )}
                    </div>

                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                      {obj.distance_m !== null && (
                        <span className="font-mono" style={{ fontSize: '0.725rem', color: '#38bdf8' }}>
                          {obj.distance_m}m
                        </span>
                      )}
                      <span className="font-mono" style={{ fontSize: '0.75rem', color: '#94a3b8' }}>
                        {(obj.confidence * 100).toFixed(0)}%
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
