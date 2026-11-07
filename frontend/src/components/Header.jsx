import React, { useState, useEffect } from 'react';
import {
  IconShield,
  IconVideo,
  IconClock,
  IconDatabase,
  IconActivity,
  IconPlay,
  IconPause,
  IconCamera,
  IconFilm,
} from './Icons';

export default function Header({
  activeTab,
  setActiveTab,
  monitoringActive,
  onToggleMonitoring,
  telemetry,
  stats,
  selectedSource = 'webcam',
  onSelectSource,
}) {
  const [timeStr, setTimeStr] = useState('');

  useEffect(() => {
    const update = () => {
      const now = new Date();
      setTimeStr(now.toLocaleTimeString('en-US', { hour12: false }));
    };
    update();
    const interval = setInterval(update, 1000);
    return () => clearInterval(interval);
  }, []);

  const navItems = [
    { id: 'live', label: 'Live Monitor', icon: IconVideo },
    {
      id: 'timeline',
      label: 'Incident Timeline',
      icon: IconClock,
      count: stats?.total_incidents,
    },
    {
      id: 'evidence',
      label: 'Evidence Review',
      icon: IconDatabase,
      count: stats?.evidence_count,
    },
    { id: 'health', label: 'System Health', icon: IconActivity },
  ];

  return (
    <header
      style={{
        background: 'var(--bg-sidebar)',
        borderBottom: '1px solid var(--border-subtle)',
        padding: '0.65rem 1.5rem',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        userSelect: 'none',
      }}
    >
      {/* ── Brand Logo & Title ── */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
        <div
          style={{
            background: 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)',
            color: '#fff',
            padding: '0.45rem',
            borderRadius: '6px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            boxShadow: '0 2px 6px rgba(2, 132, 199, 0.3)',
          }}
        >
          <IconShield size={20} />
        </div>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span style={{ fontWeight: 700, fontSize: '1rem', letterSpacing: '0.04em', color: '#fff' }}>
              L&T CCTV AI
            </span>
            <span
              style={{
                fontSize: '0.7rem',
                background: '#1e293b',
                color: '#94a3b8',
                padding: '1px 6px',
                borderRadius: '3px',
                fontWeight: 600,
              }}
            >
              PROTOTYPE
            </span>
          </div>
          <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', letterSpacing: '0.02em' }}>
            Multi-Stage Intelligent Security Monitoring
          </div>
        </div>
      </div>

      {/* ── Navigation Tabs ── */}
      <nav style={{ display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              style={{
                background: isActive ? 'var(--bg-card-active)' : 'transparent',
                border: '1px solid',
                borderColor: isActive ? 'var(--border-medium)' : 'transparent',
                color: isActive ? '#fff' : 'var(--text-muted)',
                padding: '0.45rem 0.85rem',
                borderRadius: '6px',
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: '0.45rem',
                fontSize: '0.825rem',
                fontWeight: isActive ? 600 : 500,
                transition: 'all 0.15s ease',
              }}
            >
              <Icon size={16} />
              <span>{item.label}</span>
              {typeof item.count === 'number' && item.count > 0 && (
                <span
                  style={{
                    background: isActive ? '#0284c7' : '#334155',
                    color: '#fff',
                    borderRadius: '999px',
                    padding: '0 6px',
                    fontSize: '0.675rem',
                    fontWeight: 700,
                  }}
                >
                  {item.count}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* ── Header Right: Telemetry & Monitoring Controls ── */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
        {/* Real-time Clock */}
        <div
          className="font-mono"
          style={{
            color: 'var(--text-muted)',
            fontSize: '0.85rem',
            background: 'var(--bg-card)',
            border: '1px solid var(--border-subtle)',
            padding: '0.3rem 0.65rem',
            borderRadius: '4px',
            display: 'flex',
            alignItems: 'center',
            gap: '0.35rem',
          }}
        >
          <span style={{ color: 'var(--accent-blue)', fontWeight: 600 }}>UTC</span>
          <span>{timeStr}</span>
        </div>

        {/* ── Global Input Source Selector Toolbar ── */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            background: 'rgba(15, 23, 42, 0.85)',
            padding: '3px 4px',
            borderRadius: '6px',
            border: '1px solid var(--border-medium)',
            gap: '3px',
          }}
        >
          <button
            onClick={() => onSelectSource && onSelectSource('webcam')}
            disabled={monitoringActive}
            title={monitoringActive ? 'Input source cannot be changed while monitoring is running' : 'Switch to Live Webcam Surveillance'}
            style={{
              background:
                selectedSource === 'webcam'
                  ? 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)'
                  : 'transparent',
              color: selectedSource === 'webcam' ? '#fff' : 'var(--text-muted)',
              border: 'none',
              padding: '5px 11px',
              borderRadius: '4px',
              cursor: monitoringActive ? 'not-allowed' : 'pointer',
              fontSize: '0.775rem',
              fontWeight: 600,
              display: 'flex',
              alignItems: 'center',
              gap: '0.4rem',
              transition: 'all 0.15s ease',
              boxShadow: selectedSource === 'webcam' ? '0 1px 4px rgba(2, 132, 199, 0.4)' : 'none',
            }}
          >
            <IconCamera size={13} />
            <span>Webcam</span>
          </button>
          <button
            onClick={() => onSelectSource && onSelectSource('video')}
            disabled={monitoringActive}
            title={monitoringActive ? 'Input source cannot be changed while monitoring is running' : 'Switch to Upload Video Analysis'}
            style={{
              background:
                selectedSource === 'video'
                  ? 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)'
                  : 'transparent',
              color: selectedSource === 'video' ? '#fff' : 'var(--text-muted)',
              border: 'none',
              padding: '5px 11px',
              borderRadius: '4px',
              cursor: monitoringActive ? 'not-allowed' : 'pointer',
              fontSize: '0.775rem',
              fontWeight: 600,
              display: 'flex',
              alignItems: 'center',
              gap: '0.4rem',
              transition: 'all 0.15s ease',
              boxShadow: selectedSource === 'video' ? '0 1px 4px rgba(2, 132, 199, 0.4)' : 'none',
            }}
          >
            <IconFilm size={13} />
            <span>Upload Video</span>
          </button>
        </div>

        {/* Live Input State Indicator */}
        <div
          className={`badge ${
            !monitoringActive
              ? 'badge-gray'
              : telemetry?.input_source === 'uploaded_video'
              ? telemetry?.video_info?.status === 'PAUSED'
                ? 'badge-amber'
                : 'badge-blue'
              : 'badge-green'
          }`}
          style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}
        >
          <div
            className={
              monitoringActive && telemetry?.video_info?.status !== 'PAUSED' ? 'pulse-indicator' : ''
            }
            style={{ width: 6, height: 6 }}
          />
          <span>
            {!monitoringActive
              ? 'MONITORING IDLE'
              : telemetry?.input_source === 'uploaded_video'
              ? telemetry?.video_info?.status === 'PAUSED'
                ? 'VIDEO PAUSED'
                : 'VIDEO PROCESSING'
              : 'CAMERA ONLINE'}
          </span>
        </div>

        {/* Start / Stop Toggle Button */}
        <button
          onClick={() => {
            if (!monitoringActive && selectedSource === 'video') {
              setActiveTab('live');
            } else {
              onToggleMonitoring();
            }
          }}
          className={`btn ${monitoringActive ? 'btn-danger' : 'btn-success'}`}
          style={{ minWidth: '140px' }}
        >
          {monitoringActive ? (
            <>
              <IconPause size={14} />
              <span>Stop Monitoring</span>
            </>
          ) : selectedSource === 'video' ? (
            <>
              <IconFilm size={14} />
              <span>Video Analysis</span>
            </>
          ) : (
            <>
              <IconPlay size={14} />
              <span>Start Monitoring</span>
            </>
          )}
        </button>
      </div>
    </header>
  );
}
