import React, { useState, useRef, useEffect } from 'react';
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
  IconPlay,
  IconPause,
  IconUpload,
  IconFile,
  IconFilm,
  IconRefresh,
} from './Icons';

export default function LiveMonitor({
  telemetry,
  monitoringActive,
  onStartMonitoring,
  onViewIncident,
  recentIncidents = [],
  onRefreshData,
  setActiveTab,
  selectedSource: propSelectedSource,
  onSelectSource: propOnSelectSource,
}) {
  // Input source selection: 'webcam' or 'video'
  const [localSource, setLocalSource] = useState('webcam');
  const selectedSource = propSelectedSource || localSource;
  const setSelectedSource = (source) => {
    if (propOnSelectSource) {
      propOnSelectSource(source);
    } else {
      setLocalSource(source);
    }
  };
  const [fullscreen, setFullscreen] = useState(false);

  // Video Upload State
  const [uploadedVideoInfo, setUploadedVideoInfo] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const fileInputRef = useRef(null);

  // Video Playback Controls State
  const [isSeeking, setIsSeeking] = useState(false);
  const [seekValue, setSeekValue] = useState(0);

  // Video Completion Summary Modal State
  const [completionSummary, setCompletionSummary] = useState(null);
  const [showCompletionModal, setShowCompletionModal] = useState(false);

  // Sync selectedSource with telemetry when monitoring becomes active
  useEffect(() => {
    if (monitoringActive && telemetry?.input_source) {
      if (telemetry.input_source === 'uploaded_video') {
        setSelectedSource('video');
      } else if (telemetry.input_source === 'webcam') {
        setSelectedSource('webcam');
      }
    }
  }, [monitoringActive, telemetry?.input_source]);

  // Check for session summary from telemetry or fetch if completed
  useEffect(() => {
    if (telemetry?.session_summary) {
      setCompletionSummary(telemetry.session_summary);
      setShowCompletionModal(true);
    }
  }, [telemetry?.session_summary]);

  const activeSourceMode = telemetry?.input_source || (selectedSource === 'video' ? 'uploaded_video' : 'webcam');
  const isVideoMode = activeSourceMode === 'uploaded_video';
  const videoInfo = telemetry?.video_info;
  const isPaused = videoInfo?.status === 'PAUSED';

  // Toggle fullscreen for video viewport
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

  // ── Video File Upload Handler ──
  const handleFileUpload = async (file) => {
    if (!file) return;

    const allowed = ['.mp4', '.avi', '.mov', '.mkv'];
    const ext = file.name.substring(file.name.lastIndexOf('.')).toLowerCase();
    if (!allowed.includes(ext)) {
      setUploadError(`Unsupported video format '${ext}'. Please upload an MP4, AVI, MOV, or MKV file.`);
      return;
    }

    setIsUploading(true);
    setUploadError(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/api/monitoring/upload-video', {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || 'Unable to process this video. The file may be unsupported or corrupted.');
      }

      const data = await res.json();
      setUploadedVideoInfo(data);
      setUploadError(null);
    } catch (err) {
      console.error('Upload failed:', err);
      setUploadError(err.message || 'Unable to process this video. The file may be unsupported or corrupted.');
      setUploadedVideoInfo(null);
    } finally {
      setIsUploading(false);
    }
  };

  // Drag and drop handlers
  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  };

  // ── Start Uploaded Video Monitoring ──
  const handleStartVideoAnalysis = async () => {
    if (!uploadedVideoInfo) return;
    setUploadError(null);

    try {
      const res = await fetch('/api/monitoring/start-video', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          video_id: uploadedVideoInfo.video_id,
          filename: uploadedVideoInfo.filename,
        }),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Failed to start video analysis session.');
      }

      if (onRefreshData) onRefreshData();
    } catch (err) {
      console.error('Failed to start video analysis:', err);
      setUploadError(err.message);
    }
  };

  // ── Pause Video ──
  const handlePauseVideo = async () => {
    try {
      await fetch('/api/monitoring/pause', { method: 'POST' });
    } catch (e) {
      console.error('Pause failed', e);
    }
  };

  // ── Resume Video ──
  const handleResumeVideo = async () => {
    try {
      await fetch('/api/monitoring/resume', { method: 'POST' });
    } catch (e) {
      console.error('Resume failed', e);
    }
  };

  // ── Seek Video ──
  const handleSeekCommit = async (seconds) => {
    setIsSeeking(false);
    try {
      await fetch('/api/monitoring/seek', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ seconds }),
      });
    } catch (e) {
      console.error('Seek failed', e);
    }
  };

  // ── Stop Active Session ──
  const handleStopSession = async () => {
    try {
      const res = await fetch('/api/monitoring/stop', { method: 'POST' });
      if (res.ok) {
        const data = await res.json();
        if (data.session_summary) {
          setCompletionSummary(data.session_summary);
          setShowCompletionModal(true);
        }
        if (onRefreshData) onRefreshData();
      }
    } catch (e) {
      console.error('Stop failed', e);
    }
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
                {isVideoMode && videoInfo?.current_position_str && (
                  <span style={{ marginLeft: '12px', color: '#38bdf8' }}>
                    Video Time: <strong className="font-mono">{videoInfo.current_position_str}</strong>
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

      {/* ── Input Source Selector Toolbar ── */}
      <div
        className="card"
        style={{
          padding: '0.85rem 1.25rem',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '1rem',
          background: 'linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(30, 41, 59, 0.85) 100%)',
          border: '1px solid #0284c7',
          borderRadius: '8px',
          boxShadow: '0 4px 16px rgba(2, 132, 199, 0.15)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '1.25rem', flexWrap: 'wrap' }}>
          <div>
            <div style={{ fontSize: '0.725rem', fontWeight: 800, color: '#38bdf8', letterSpacing: '0.08em', textTransform: 'uppercase' }}>
              Monitoring Input Source
            </div>
            <div style={{ fontSize: '0.775rem', color: 'var(--text-dim)', marginTop: '2px' }}>
              Select live camera feed or upload recorded CCTV video for unified AI inference
            </div>
          </div>
          <div
            style={{
              display: 'inline-flex',
              background: '#090d14',
              padding: '4px',
              borderRadius: '8px',
              border: '1px solid #334155',
            }}
          >
            <button
              onClick={() => {
                if (!monitoringActive) setSelectedSource('webcam');
              }}
              disabled={monitoringActive}
              title={monitoringActive ? 'Cannot switch input source while monitoring is running' : 'Switch to Live Webcam'}
              style={{
                background:
                  (monitoringActive ? activeSourceMode === 'webcam' : selectedSource === 'webcam')
                    ? 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)'
                    : 'transparent',
                color:
                  (monitoringActive ? activeSourceMode === 'webcam' : selectedSource === 'webcam')
                    ? '#fff'
                    : '#94a3b8',
                border: 'none',
                padding: '7px 16px',
                borderRadius: '6px',
                cursor: monitoringActive ? 'not-allowed' : 'pointer',
                fontSize: '0.825rem',
                fontWeight: 600,
                display: 'flex',
                alignItems: 'center',
                gap: '0.5rem',
                transition: 'all 0.15s ease',
                boxShadow:
                  (monitoringActive ? activeSourceMode === 'webcam' : selectedSource === 'webcam')
                    ? '0 2px 8px rgba(2, 132, 199, 0.4)'
                    : 'none',
              }}
            >
              <IconCamera size={15} />
              <span>Live Webcam</span>
            </button>
            <button
              onClick={() => {
                if (!monitoringActive) setSelectedSource('video');
              }}
              disabled={monitoringActive}
              title={monitoringActive ? 'Cannot switch input source while monitoring is running' : 'Switch to Uploaded Video'}
              style={{
                background:
                  (monitoringActive ? activeSourceMode === 'uploaded_video' : selectedSource === 'video')
                    ? 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)'
                    : 'transparent',
                color:
                  (monitoringActive ? activeSourceMode === 'uploaded_video' : selectedSource === 'video')
                    ? '#fff'
                    : '#94a3b8',
                border: 'none',
                padding: '7px 16px',
                borderRadius: '6px',
                cursor: monitoringActive ? 'not-allowed' : 'pointer',
                fontSize: '0.825rem',
                fontWeight: 600,
                display: 'flex',
                alignItems: 'center',
                gap: '0.5rem',
                transition: 'all 0.15s ease',
                boxShadow:
                  (monitoringActive ? activeSourceMode === 'uploaded_video' : selectedSource === 'video')
                    ? '0 2px 8px rgba(2, 132, 199, 0.4)'
                    : 'none',
              }}
            >
              <IconFilm size={15} />
              <span>Upload Video</span>
            </button>
          </div>
        </div>

        {/* Source Status & Session Info Indicator */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem' }}>
          {isVideoMode ? (
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.8rem' }}>
              <span className="badge badge-purple" style={{ padding: '3px 8px' }}>
                <span className="pulse-indicator" style={{ background: '#a855f7' }} />
                UPLOADED VIDEO
              </span>
              <span
                className="font-mono"
                style={{
                  color: '#fff',
                  maxWidth: '240px',
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                  whiteSpace: 'nowrap',
                }}
              >
                {videoInfo?.filename || uploadedVideoInfo?.filename || 'Ready to upload'}
              </span>
              {videoInfo?.current_position_str && (
                <span className="font-mono" style={{ color: '#38bdf8' }}>
                  [{videoInfo.current_position_str} / {videoInfo.total_duration_str}]
                </span>
              )}
            </div>
          ) : (
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.8rem' }}>
              <span className="badge badge-green" style={{ padding: '3px 8px' }}>
                {monitoringActive && <span className="pulse-indicator" style={{ background: '#22c55e' }} />}
                LIVE WEBCAM
              </span>
              <span className="font-mono" style={{ color: 'var(--text-dim)' }}>
                Index: {telemetry?.camera?.index ?? 0}
              </span>
            </div>
          )}
        </div>
      </div>

      {/* ── Main Monitoring Grid ── */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'minmax(0, 1.8fr) minmax(360px, 1fr)',
          gap: '1.25rem',
          alignItems: 'start',
        }}
      >
        {/* ── Left Column: Video Viewport & Playback Controls ── */}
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
                    color: isVideoMode ? '#c084fc' : '#94a3b8',
                  }}
                >
                  {isVideoMode ? `SOURCE: VIDEO • ${videoInfo?.filename || 'FILE'}` : 'CAM-01 • WEBCAM 0'}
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
                {isVideoMode && isPaused && (
                  <span className="badge badge-yellow" style={{ fontSize: '0.7rem' }}>
                    PAUSED
                  </span>
                )}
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
                  alt="CCTV Processed Feed"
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
              ) : selectedSource === 'video' ? (
                /* Uploaded Video Setup View */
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
                    padding: '2rem',
                    background: '#090d14',
                    textAlign: 'center',
                  }}
                >
                  {uploadedVideoInfo ? (
                    /* Video Metadata Ready Card */
                    <div
                      style={{
                        background: 'var(--bg-card)',
                        border: '1px solid var(--border-medium)',
                        borderRadius: '8px',
                        padding: '1.5rem',
                        maxWidth: '480px',
                        width: '100%',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: '1rem',
                        alignItems: 'center',
                      }}
                    >
                      <div
                        style={{
                          background: '#1e293b',
                          padding: '0.85rem',
                          borderRadius: '50%',
                          color: '#38bdf8',
                        }}
                      >
                        <IconFilm size={32} />
                      </div>
                      <div>
                        <div style={{ fontWeight: 700, fontSize: '1.05rem', color: '#fff' }}>
                          {uploadedVideoInfo.filename}
                        </div>
                        <div style={{ fontSize: '0.8rem', color: 'var(--text-dim)', marginTop: '2px' }}>
                          Video validated & ready for central inference monitoring
                        </div>
                      </div>

                      <div
                        style={{
                          display: 'grid',
                          gridTemplateColumns: 'repeat(4, 1fr)',
                          gap: '0.5rem',
                          width: '100%',
                          background: 'var(--bg-app)',
                          padding: '0.75rem',
                          borderRadius: '6px',
                          border: '1px solid var(--border-subtle)',
                        }}
                      >
                        <div>
                          <div style={{ fontSize: '0.675rem', color: 'var(--text-dim)' }}>DURATION</div>
                          <div className="font-mono" style={{ fontWeight: 600, color: '#fff' }}>
                            {uploadedVideoInfo.duration_str}
                          </div>
                        </div>
                        <div>
                          <div style={{ fontSize: '0.675rem', color: 'var(--text-dim)' }}>RESOLUTION</div>
                          <div className="font-mono" style={{ fontWeight: 600, color: '#38bdf8' }}>
                            {uploadedVideoInfo.resolution}
                          </div>
                        </div>
                        <div>
                          <div style={{ fontSize: '0.675rem', color: 'var(--text-dim)' }}>FPS</div>
                          <div className="font-mono" style={{ fontWeight: 600, color: '#34d399' }}>
                            {uploadedVideoInfo.fps}
                          </div>
                        </div>
                        <div>
                          <div style={{ fontSize: '0.675rem', color: 'var(--text-dim)' }}>SIZE</div>
                          <div className="font-mono" style={{ fontWeight: 600, color: '#fff' }}>
                            {uploadedVideoInfo.size_mb} MB
                          </div>
                        </div>
                      </div>

                      <div style={{ display: 'flex', gap: '0.75rem', width: '100%' }}>
                        <button
                          onClick={handleStartVideoAnalysis}
                          className="btn btn-success"
                          style={{ flex: 1, padding: '0.6rem 1rem' }}
                        >
                          <IconPlay size={16} />
                          <span>Start Analysis</span>
                        </button>
                        <button
                          onClick={() => {
                            setUploadedVideoInfo(null);
                            setUploadError(null);
                          }}
                          className="btn btn-secondary"
                        >
                          Choose Other
                        </button>
                      </div>
                    </div>
                  ) : (
                    /* Video Upload Drag & Drop Zone */
                    <div
                      onDragOver={handleDragOver}
                      onDragLeave={handleDragLeave}
                      onDrop={handleDrop}
                      style={{
                        border: isDragOver ? '2px dashed #0284c7' : '2px dashed var(--border-medium)',
                        background: isDragOver ? 'rgba(2, 132, 199, 0.08)' : 'rgba(15, 23, 42, 0.5)',
                        borderRadius: '10px',
                        padding: '2rem 1.5rem',
                        maxWidth: '460px',
                        width: '100%',
                        display: 'flex',
                        flexDirection: 'column',
                        alignItems: 'center',
                        gap: '0.85rem',
                        transition: 'all 0.15s ease',
                      }}
                    >
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept=".mp4,.avi,.mov,.mkv"
                        onChange={(e) => {
                          if (e.target.files && e.target.files[0]) {
                            handleFileUpload(e.target.files[0]);
                          }
                        }}
                        style={{ display: 'none' }}
                      />

                      <div
                        style={{
                          background: '#161e2e',
                          padding: '1rem',
                          borderRadius: '50%',
                          color: '#38bdf8',
                        }}
                      >
                        {isUploading ? <IconRefresh size={32} className="pulse-indicator" /> : <IconUpload size={32} />}
                      </div>

                      <div>
                        <div style={{ fontWeight: 600, fontSize: '1rem', color: '#e2e8f0' }}>
                          {isUploading ? 'Uploading and validating video...' : 'Drag & drop video here'}
                        </div>
                        <div style={{ color: '#64748b', fontSize: '0.8rem', marginTop: '4px' }}>
                          or click below to choose a file from your computer
                        </div>
                      </div>

                      <button
                        onClick={() => fileInputRef.current?.click()}
                        disabled={isUploading}
                        className="btn btn-primary"
                        style={{ marginTop: '0.25rem' }}
                      >
                        <IconFilm size={14} />
                        <span>Choose Video</span>
                      </button>

                      <div style={{ fontSize: '0.725rem', color: '#64748b' }}>
                        Supported formats: <strong>MP4 • AVI • MOV • MKV</strong> (up to 500 MB)
                      </div>

                      <button
                        onClick={() => setSelectedSource('webcam')}
                        className="btn btn-secondary btn-sm"
                        style={{ marginTop: '0.35rem', gap: '0.4rem', color: '#94a3b8', fontSize: '0.775rem' }}
                      >
                        <IconCamera size={13} />
                        <span>Switch to Live Webcam Surveillance</span>
                      </button>

                      {uploadError && (
                        <div
                          style={{
                            background: 'rgba(239, 68, 68, 0.15)',
                            border: '1px solid #ef4444',
                            borderRadius: '6px',
                            padding: '0.5rem 0.85rem',
                            color: '#f87171',
                            fontSize: '0.8rem',
                            marginTop: '0.5rem',
                            maxWidth: '100%',
                          }}
                        >
                          {uploadError}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              ) : (
                /* Webcam Idle Screen */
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
                    <IconCamera size={36} />
                  </div>
                  <div style={{ textAlign: 'center' }}>
                    <div style={{ fontWeight: 600, fontSize: '1rem', color: '#e2e8f0' }}>
                      Webcam Monitoring Idle
                    </div>
                    <div style={{ color: '#64748b', fontSize: '0.8rem', marginTop: '4px' }}>
                      Click below to initialize AI models and start live CCTV feed
                    </div>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.65rem' }}>
                    <button onClick={onStartMonitoring} className="btn btn-success" style={{ padding: '0.65rem 1.6rem', fontSize: '0.9rem' }}>
                      <IconPlay size={16} />
                      <span>Start Webcam Monitoring</span>
                    </button>
                    <button
                      onClick={() => setSelectedSource('video')}
                      className="btn btn-secondary btn-sm"
                      style={{ gap: '0.45rem', color: '#94a3b8', fontSize: '0.8rem' }}
                    >
                      <IconFilm size={14} />
                      <span>Or analyze an uploaded video file instead</span>
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* ── Uploaded Video Playback Controls Bar (When Video Active) ── */}
            {isVideoMode && monitoringActive && (
              <div
                style={{
                  padding: '0.75rem 1rem',
                  background: '#0a0e17',
                  borderTop: '1px solid var(--border-subtle)',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '0.5rem',
                }}
              >
                {/* Seek Scrubber */}
                <input
                  type="range"
                  min={0}
                  max={videoInfo?.duration_seconds || 100}
                  step={0.5}
                  value={isSeeking ? seekValue : videoInfo?.current_position_seconds || 0}
                  onMouseDown={() => setIsSeeking(true)}
                  onTouchStart={() => setIsSeeking(true)}
                  onChange={(e) => setSeekValue(parseFloat(e.target.value))}
                  onMouseUp={(e) => handleSeekCommit(parseFloat(e.target.value))}
                  onTouchEnd={(e) => handleSeekCommit(parseFloat(e.target.value))}
                  style={{
                    width: '100%',
                    accentColor: '#38bdf8',
                    cursor: 'pointer',
                    height: '4px',
                  }}
                />

                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                    {isPaused ? (
                      <button
                        onClick={handleResumeVideo}
                        className="btn btn-primary btn-sm"
                        style={{ padding: '4px 10px' }}
                      >
                        <IconPlay size={13} />
                        <span>Resume</span>
                      </button>
                    ) : (
                      <button
                        onClick={handlePauseVideo}
                        className="btn btn-secondary btn-sm"
                        style={{ padding: '4px 10px' }}
                      >
                        <IconPause size={13} />
                        <span>Pause</span>
                      </button>
                    )}

                    <span className="font-mono" style={{ fontSize: '0.8rem', color: '#fff' }}>
                      <strong style={{ color: '#38bdf8' }}>{videoInfo?.current_position_str || '00:00:00'}</strong> /{' '}
                      {videoInfo?.total_duration_str || '00:00:00'}
                    </span>

                    <span
                      className={`badge ${isPaused ? 'badge-yellow' : 'badge-blue'}`}
                      style={{ fontSize: '0.675rem' }}
                    >
                      {videoInfo?.status || 'PROCESSING'}
                    </span>
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                    <span className="font-mono" style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
                      PROGRESS: <strong>{videoInfo?.progress_percent || 0}%</strong>
                    </span>
                    <button
                      onClick={handleStopSession}
                      className="btn btn-danger btn-sm"
                      style={{ padding: '3px 8px' }}
                    >
                      <span>Stop Analysis</span>
                    </button>
                  </div>
                </div>
              </div>
            )}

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
                  {isVideoMode ? 'PROCESSING FPS: ' : 'STREAM FPS: '}
                  <strong style={{ color: '#fff' }}>{fps.toFixed(1)}</strong>
                  {isVideoMode && videoInfo?.video_fps ? (
                    <span style={{ color: 'var(--text-dim)', marginLeft: '4px' }}>
                      (video: {videoInfo.video_fps} fps)
                    </span>
                  ) : null}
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
                      {inc.input_source === 'uploaded_video' && (
                        <span className="badge badge-purple" style={{ fontSize: '0.625rem', padding: '1px 5px' }}>
                          VIDEO
                        </span>
                      )}
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                      {inc.input_source === 'uploaded_video' && inc.video_time_start ? (
                        <span style={{ color: '#38bdf8' }}>
                          Video Time: <strong>{inc.video_time_start}</strong>
                        </span>
                      ) : null}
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
                No individuals currently in frame.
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

      {/* ── Video Analysis Complete Summary Modal (Requirement 49) ── */}
      {showCompletionModal && completionSummary && (
        <div className="modal-overlay" onClick={() => setShowCompletionModal(false)}>
          <div className="modal-container" onClick={(e) => e.stopPropagation()} style={{ maxWidth: '580px' }}>
            <div
              style={{
                padding: '1.25rem 1.5rem',
                borderBottom: '1px solid var(--border-medium)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
                <span className="badge badge-green">COMPLETED</span>
                <span style={{ fontSize: '1rem', color: '#fff', fontWeight: 700 }}>
                  VIDEO ANALYSIS COMPLETE
                </span>
              </div>
              <button
                onClick={() => setShowCompletionModal(false)}
                style={{
                  background: 'transparent',
                  border: 'none',
                  color: 'var(--text-dim)',
                  cursor: 'pointer',
                  fontSize: '1.2rem',
                }}
              >
                ✕
              </button>
            </div>

            <div style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              <div style={{ fontSize: '0.875rem', color: '#cbd5e1' }}>
                The uploaded video has finished processing through the central inference and monitoring pipeline.
              </div>

              {/* Statistics Grid */}
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(2, 1fr)',
                  gap: '0.85rem',
                  background: 'var(--bg-app)',
                  padding: '1rem',
                  borderRadius: '8px',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                    Source Video
                  </div>
                  <div className="font-mono" style={{ fontWeight: 600, color: '#fff', wordBreak: 'break-all' }}>
                    {completionSummary.video_filename || 'video file'}
                  </div>
                </div>

                <div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                    Total Video Duration
                  </div>
                  <div className="font-mono" style={{ fontWeight: 600, color: '#38bdf8' }}>
                    {completionSummary.duration_str || `${completionSummary.duration_seconds}s`}
                  </div>
                </div>

                <div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                    Incidents Recorded
                  </div>
                  <div style={{ fontSize: '1.25rem', fontWeight: 700, color: completionSummary.incidents_recorded > 0 ? '#f87171' : '#34d399' }}>
                    {completionSummary.incidents_recorded}
                  </div>
                </div>

                <div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                    Evidence Clips Saved
                  </div>
                  <div style={{ fontSize: '1.25rem', fontWeight: 700, color: '#38bdf8' }}>
                    {completionSummary.evidence_clips_saved}
                  </div>
                </div>

                <div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                    Email Alerts Sent
                  </div>
                  <div style={{ fontSize: '1.25rem', fontWeight: 700, color: '#facc15' }}>
                    {completionSummary.emails_sent}
                  </div>
                </div>

                <div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                    Total Frames Processed
                  </div>
                  <div className="font-mono" style={{ fontSize: '1.1rem', fontWeight: 600, color: '#fff' }}>
                    {completionSummary.frames_processed}
                  </div>
                </div>
              </div>

              {/* Observed Suspicious Objects */}
              {completionSummary.suspicious_objects_detected?.length > 0 && (
                <div style={{ background: 'rgba(239, 68, 68, 0.08)', padding: '0.75rem 1rem', borderRadius: '6px', border: '1px solid rgba(239, 68, 68, 0.25)' }}>
                  <div style={{ fontSize: '0.75rem', fontWeight: 600, color: '#f87171', textTransform: 'uppercase', marginBottom: '0.35rem' }}>
                    Suspicious Objects Confirmed
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
                    {completionSummary.suspicious_objects_detected.map((obj, i) => (
                      <span key={i} className="badge badge-red">
                        {obj}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {/* Observed People */}
              {completionSummary.people_observed?.length > 0 && (
                <div style={{ background: 'rgba(56, 189, 248, 0.08)', padding: '0.75rem 1rem', borderRadius: '6px', border: '1px solid rgba(56, 189, 248, 0.25)' }}>
                  <div style={{ fontSize: '0.75rem', fontWeight: 600, color: '#38bdf8', textTransform: 'uppercase', marginBottom: '0.35rem' }}>
                    Recognized Individuals Observed
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
                    {completionSummary.people_observed.map((person, i) => (
                      <span key={i} className="badge badge-blue">
                        {person}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {/* Modal Actions */}
              <div style={{ display: 'flex', gap: '0.75rem', marginTop: '0.5rem' }}>
                {setActiveTab && (
                  <>
                    <button
                      onClick={() => {
                        setShowCompletionModal(false);
                        setActiveTab('timeline');
                      }}
                      className="btn btn-primary"
                      style={{ flex: 1 }}
                    >
                      <IconClock size={14} />
                      <span>Review Incidents</span>
                    </button>
                    <button
                      onClick={() => {
                        setShowCompletionModal(false);
                        setActiveTab('evidence');
                      }}
                      className="btn btn-secondary"
                      style={{ flex: 1 }}
                    >
                      <IconVideo size={14} />
                      <span>View Evidence Clips</span>
                    </button>
                  </>
                )}
                <button
                  onClick={() => {
                    setShowCompletionModal(false);
                    setUploadedVideoInfo(null);
                  }}
                  className="btn btn-secondary"
                >
                  Analyze Another
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
