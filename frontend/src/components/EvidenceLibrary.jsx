import React, { useState, useEffect, useRef } from 'react';
import {
  IconVideo,
  IconPlay,
  IconPause,
  IconDownload,
  IconMaximize,
  IconShield,
  IconClock,
  IconUser,
  IconBox,
  IconCheckCircle,
} from './Icons';

export default function EvidenceLibrary({ selectedIncidentId, onClearSelected }) {
  const [incidents, setIncidents] = useState([]);
  const [activeIncident, setActiveIncident] = useState(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playbackSpeed, setPlaybackSpeed] = useState(1.0);
  const [videoError, setVideoError] = useState(false);

  const videoRef = useRef(null);

  const loadIncidents = async () => {
    try {
      const res = await fetch('/api/incidents?page_size=100');
      if (res.ok) {
        const data = await res.json();
        const items = data.items || [];
        setIncidents(items);

        // If an incident ID was requested, activate it
        if (selectedIncidentId) {
          const match = items.find((i) => i.incident_id === selectedIncidentId);
          if (match) setActiveIncident(match);
        } else if (items.length > 0 && !activeIncident) {
          // Default to first incident with evidence, or first incident
          const withEvidence = items.find((i) => i.evidence_available);
          setActiveIncident(withEvidence || items[0]);
        }
      }
    } catch (e) {
      console.error('Failed to load evidence library', e);
    }
  };

  useEffect(() => {
    loadIncidents();
  }, [selectedIncidentId]);

  const handleSelectIncident = (inc) => {
    setActiveIncident(inc);
    setIsPlaying(false);
    setCurrentTime(0);
    setVideoError(false);
  };

  const togglePlay = () => {
    if (!videoRef.current) return;
    if (videoRef.current.paused) {
      videoRef.current.play();
      setIsPlaying(true);
    } else {
      videoRef.current.pause();
      setIsPlaying(false);
    }
  };

  const handleTimeUpdate = () => {
    if (videoRef.current) {
      setCurrentTime(videoRef.current.currentTime);
      setDuration(videoRef.current.duration || 0);
    }
  };

  const handleSeek = (e) => {
    const val = parseFloat(e.target.value);
    setCurrentTime(val);
    if (videoRef.current) {
      videoRef.current.currentTime = val;
    }
  };

  const changeSpeed = (speed) => {
    setPlaybackSpeed(speed);
    if (videoRef.current) {
      videoRef.current.playbackRate = speed;
    }
  };

  const toggleFullscreen = () => {
    if (!videoRef.current) return;
    if (videoRef.current.requestFullscreen) {
      videoRef.current.requestFullscreen();
    }
  };

  const formatSeconds = (sec) => {
    if (!sec || isNaN(sec)) return '00:00';
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  };

  const videoSrc = activeIncident?.incident_id
    ? `/api/incidents/${activeIncident.incident_id}/evidence/video`
    : null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      {/* ── Evidence Review Workspace ── */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'minmax(0, 1.8fr) minmax(360px, 1fr)',
          gap: '1.25rem',
          alignItems: 'start',
        }}
      >
        {/* ── Left Column: Video Player & Controls ── */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div
            className="card"
            style={{
              padding: 0,
              background: '#040608',
              overflow: 'hidden',
              borderRadius: '8px',
              border: '1px solid var(--border-medium)',
              boxShadow: '0 8px 24px rgba(0,0,0,0.5)',
            }}
          >
            {/* Player Viewport */}
            <div
              style={{
                position: 'relative',
                width: '100%',
                paddingTop: '56.25%',
                background: '#000',
              }}
            >
              {videoSrc && activeIncident?.evidence_available && !videoError ? (
                <video
                  ref={videoRef}
                  src={videoSrc}
                  onTimeUpdate={handleTimeUpdate}
                  onEnded={() => setIsPlaying(false)}
                  onError={() => setVideoError(true)}
                  style={{
                    position: 'absolute',
                    top: 0,
                    left: 0,
                    width: '100%',
                    height: '100%',
                    objectFit: 'contain',
                  }}
                  playsInline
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
                    gap: '0.75rem',
                    color: 'var(--text-dim)',
                    background: '#090d14',
                  }}
                >
                  <IconVideo size={36} />
                  <div style={{ fontSize: '0.9rem', color: '#94a3b8' }}>
                    {videoError
                      ? 'Error loading evidence video file'
                      : activeIncident
                      ? 'No recorded evidence video attached to this incident'
                      : 'Select an incident from the library to review evidence'}
                  </div>
                </div>
              )}
            </div>

            {/* Custom Video Control Bar */}
            <div
              style={{
                padding: '0.75rem 1rem',
                background: '#0b0f17',
                borderTop: '1px solid var(--border-subtle)',
                display: 'flex',
                flexDirection: 'column',
                gap: '0.5rem',
              }}
            >
              {/* Scrubber Range */}
              <input
                type="range"
                min={0}
                max={duration || 100}
                step={0.1}
                value={currentTime}
                onChange={handleSeek}
                disabled={!activeIncident?.evidence_available}
                style={{
                  width: '100%',
                  accentColor: 'var(--accent-blue)',
                  cursor: 'pointer',
                  height: '4px',
                }}
              />

              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
                  <button
                    onClick={togglePlay}
                    disabled={!activeIncident?.evidence_available || videoError}
                    className="btn btn-primary btn-sm"
                  >
                    {isPlaying ? <IconPause size={14} /> : <IconPlay size={14} />}
                    <span>{isPlaying ? 'Pause' : 'Play'}</span>
                  </button>

                  <span className="font-mono" style={{ fontSize: '0.75rem', color: '#94a3b8' }}>
                    {formatSeconds(currentTime)} / {formatSeconds(duration)}
                  </span>
                </div>

                {/* Speed selector & Download */}
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  {[0.5, 1.0, 1.5, 2.0].map((s) => (
                    <button
                      key={s}
                      onClick={() => changeSpeed(s)}
                      className={`btn btn-sm ${playbackSpeed === s ? 'btn-primary' : 'btn-secondary'}`}
                      style={{ padding: '2px 6px', fontSize: '0.7rem' }}
                    >
                      {s}x
                    </button>
                  ))}

                  {activeIncident?.evidence_available && (
                    <a
                      href={`/api/incidents/${activeIncident.incident_id}/evidence/download`}
                      download
                      className="btn btn-secondary btn-sm"
                      title="Download MP4 video"
                    >
                      <IconDownload size={13} />
                      <span>Download</span>
                    </a>
                  )}

                  <button onClick={toggleFullscreen} className="btn btn-secondary btn-sm" title="Fullscreen">
                    <IconMaximize size={13} />
                  </button>
                </div>
              </div>
            </div>
          </div>

          {/* Incident Description & Factual Determination Card */}
          {activeIncident && (
            <div className="card">
              <div className="card-header">
                <div className="card-title">
                  <IconShield size={16} />
                  <span>Incident Finding & Evidence Analysis</span>
                </div>
                <span className="badge badge-red">{activeIncident.status}</span>
              </div>

              <div style={{ color: '#e2e8f0', fontSize: '0.875rem', lineHeight: 1.6, marginBottom: '0.75rem' }}>
                {activeIncident.reason}
              </div>

              {activeIncident.summary_text && (
                <div
                  style={{
                    background: 'var(--bg-app)',
                    border: '1px solid var(--border-subtle)',
                    padding: '0.75rem 1rem',
                    borderRadius: '6px',
                    fontSize: '0.825rem',
                    color: '#94a3b8',
                    lineHeight: 1.5,
                  }}
                >
                  <strong style={{ color: '#fff' }}>Automated Summary:</strong> {activeIncident.summary_text}
                </div>
              )}
            </div>
          )}
        </div>

        {/* ── Right Column: Incident Evidence Library List & Metadata ── */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          {/* Active Incident Metadata Inspector */}
          {activeIncident && (
            <div className="card">
              <div className="card-header">
                <div className="card-title">
                  <IconClock size={16} />
                  <span>Metadata Inspector</span>
                </div>
                <span className="font-mono" style={{ fontSize: '0.75rem', color: '#38bdf8' }}>
                  {activeIncident.incident_id}
                </span>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem', fontSize: '0.825rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.35rem' }}>
                  <span style={{ color: 'var(--text-dim)' }}>Input Source</span>
                  <span
                    className={`badge ${
                      activeIncident.input_source === 'uploaded_video' ? 'badge-purple' : 'badge-green'
                    }`}
                  >
                    {activeIncident.input_source === 'uploaded_video' ? 'Uploaded Video' : 'Live Webcam'}
                  </span>
                </div>

                {activeIncident.input_source === 'uploaded_video' && (
                  <>
                    <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.35rem' }}>
                      <span style={{ color: 'var(--text-dim)' }}>Source Video File</span>
                      <span className="font-mono" style={{ color: '#fff', maxWidth: '200px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {activeIncident.video_filename || 'video file'}
                      </span>
                    </div>

                    <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.35rem' }}>
                      <span style={{ color: 'var(--text-dim)' }}>Incident Video Time</span>
                      <strong className="font-mono" style={{ color: '#38bdf8' }}>
                        {activeIncident.video_time_start || '00:00:00'} – {activeIncident.video_time_end || '...'}
                      </strong>
                    </div>
                  </>
                )}

                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.35rem' }}>
                  <span style={{ color: 'var(--text-dim)' }}>Detected Object(s)</span>
                  <strong style={{ color: '#f87171' }}>
                    {(activeIncident.suspicious_objects || []).join(', ').toUpperCase()}
                  </strong>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.35rem' }}>
                  <span style={{ color: 'var(--text-dim)' }}>Observed People</span>
                  <span style={{ color: '#fff' }}>
                    {(activeIncident.recognized_people || []).join(', ') || 'None identified'}
                    {activeIncident.has_unknown_person ? ' (Unknown present)' : ''}
                  </span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.35rem' }}>
                  <span style={{ color: 'var(--text-dim)' }}>Scene Action</span>
                  <span style={{ color: '#fff' }}>{activeIncident.action_at_event || '---'}</span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.35rem' }}>
                  <span style={{ color: 'var(--text-dim)' }}>Duration</span>
                  <span className="font-mono" style={{ color: '#fff' }}>
                    {activeIncident.duration_seconds}s
                  </span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #1e293b', paddingBottom: '0.35rem' }}>
                  <span style={{ color: 'var(--text-dim)' }}>Email Notification</span>
                  <span
                    className={`badge ${
                      activeIncident.email_status === 'SENT'
                        ? 'badge-green'
                        : activeIncident.email_status === 'FAILED'
                        ? 'badge-red'
                        : 'badge-gray'
                    }`}
                  >
                    {activeIncident.email_status || 'LOCAL_ONLY'}
                  </span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', paddingTop: '0.2rem' }}>
                  <span style={{ color: 'var(--text-dim)' }}>Evidence File</span>
                  <span className="font-mono" style={{ fontSize: '0.725rem', color: '#94a3b8' }}>
                    {activeIncident.evidence_available ? 'Attached (.mp4)' : 'Not Available'}
                  </span>
                </div>
              </div>
            </div>
          )}

          {/* Evidence Video List */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <IconVideo size={16} />
                <span>Recorded Clips ({incidents.length})</span>
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem', maxHeight: '360px', overflowY: 'auto' }}>
              {incidents.map((inc) => {
                const isSelected = activeIncident?.incident_id === inc.incident_id;
                return (
                  <div
                    key={inc.incident_id}
                    onClick={() => handleSelectIncident(inc)}
                    style={{
                      background: isSelected ? 'var(--bg-card-active)' : 'var(--bg-app)',
                      border: '1px solid',
                      borderColor: isSelected ? '#0284c7' : 'var(--border-subtle)',
                      borderRadius: '6px',
                      padding: '0.65rem 0.85rem',
                      cursor: 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      transition: 'border-color 0.15s ease',
                    }}
                  >
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
                        <span className="badge badge-red" style={{ fontSize: '0.65rem' }}>
                          {(inc.suspicious_objects || []).join(', ') || 'THREAT'}
                        </span>
                        <span className="font-mono" style={{ fontSize: '0.75rem', color: '#fff' }}>
                          {inc.incident_id}
                        </span>
                        {inc.input_source === 'uploaded_video' && (
                          <span className="badge badge-purple" style={{ fontSize: '0.625rem', padding: '1px 5px' }}>
                            VIDEO
                          </span>
                        )}
                      </div>
                      <div style={{ fontSize: '0.725rem', color: 'var(--text-dim)', marginTop: '2px' }}>
                        {inc.input_source === 'uploaded_video' && inc.video_time_start
                          ? `Video Time: ${inc.video_time_start} • ${inc.duration_seconds}s`
                          : `${inc.start_time?.replace('T', ' ').substring(0, 19)} • ${inc.duration_seconds}s`}
                      </div>
                    </div>

                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                      {inc.evidence_available ? (
                        <span className="badge badge-blue" style={{ fontSize: '0.65rem' }}>
                          MP4
                        </span>
                      ) : (
                        <span style={{ fontSize: '0.675rem', color: 'var(--text-dim)' }}>No clip</span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
