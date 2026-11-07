import React, { useState, useEffect } from 'react';
import {
  IconClock,
  IconAlertTriangle,
  IconSearch,
  IconUser,
  IconBox,
  IconVideo,
  IconCheckCircle,
  IconXCircle,
  IconRefresh,
} from './Icons';

export default function IncidentTimeline({ onSelectEvidence }) {
  const [incidents, setIncidents] = useState([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState('');
  const [objectFilter, setObjectFilter] = useState('');
  const [personFilter, setPersonFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [inputSourceFilter, setInputSourceFilter] = useState('');
  const [selectedIncident, setSelectedIncident] = useState(null);
  const [totalCount, setTotalCount] = useState(0);

  const fetchIncidents = async () => {
    setLoading(true);
    try {
      const params = new URLSearchParams();
      if (search.trim()) params.append('search', search.trim());
      if (objectFilter) params.append('object', objectFilter);
      if (personFilter) params.append('person', personFilter);
      if (statusFilter) params.append('status', statusFilter);
      if (inputSourceFilter) params.append('input_source', inputSourceFilter);
      params.append('page_size', '50');

      const res = await fetch(`/api/incidents?${params.toString()}`);
      if (res.ok) {
        const data = await res.json();
        setIncidents(data.items || []);
        setTotalCount(data.total || 0);
      }
    } catch (err) {
      console.error('Failed to load incidents', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchIncidents();
  }, [objectFilter, personFilter, statusFilter, inputSourceFilter]);

  const handleSearchSubmit = (e) => {
    e.preventDefault();
    fetchIncidents();
  };

  const handleUpdateStatus = async (incidentId, newStatus) => {
    try {
      const res = await fetch(`/api/incidents/${incidentId}/status`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status: newStatus }),
      });
      if (res.ok) {
        fetchIncidents();
        if (selectedIncident && selectedIncident.incident_id === incidentId) {
          setSelectedIncident({ ...selectedIncident, status: newStatus });
        }
      }
    } catch (err) {
      console.error('Status update failed', err);
    }
  };

  // Group incidents by date
  const groupedIncidents = incidents.reduce((groups, inc) => {
    const dateStr = inc.start_time ? inc.start_time.split('T')[0] : 'Unknown Date';
    if (!groups[dateStr]) groups[dateStr] = [];
    groups[dateStr].push(inc);
    return groups;
  }, {});

  const formatDateLabel = (dateStr) => {
    const today = new Date().toISOString().split('T')[0];
    if (dateStr === today) return 'TODAY';
    const yesterday = new Date(Date.now() - 86400000).toISOString().split('T')[0];
    if (dateStr === yesterday) return 'YESTERDAY';
    return dateStr;
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      {/* ── Filters & Search Toolbar ── */}
      <div
        className="card"
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '1rem',
          padding: '0.85rem 1rem',
        }}
      >
        <form
          onSubmit={handleSearchSubmit}
          style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flex: '1 1 280px', maxWidth: '420px' }}
        >
          <div style={{ position: 'relative', width: '100%' }}>
            <input
              type="text"
              placeholder="Search by ID, threat object, person..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="input-field"
              style={{ width: '100%', paddingLeft: '2.2rem' }}
            />
            <span
              style={{
                position: 'absolute',
                left: '0.75rem',
                top: '50%',
                transform: 'translateY(-50%)',
                color: 'var(--text-dim)',
                display: 'flex',
              }}
            >
              <IconSearch size={16} />
            </span>
          </div>
          <button type="submit" className="btn btn-secondary">
            Filter
          </button>
        </form>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
          {/* Input Source Filter */}
          <select
            value={inputSourceFilter}
            onChange={(e) => setInputSourceFilter(e.target.value)}
            className="input-field"
            style={{ padding: '0.45rem 0.65rem' }}
          >
            <option value="">All Sources</option>
            <option value="webcam">Live Webcam</option>
            <option value="uploaded_video">Uploaded Video</option>
          </select>

          {/* Status Filter */}
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="input-field"
            style={{ padding: '0.45rem 0.65rem' }}
          >
            <option value="">All Statuses</option>
            <option value="CONFIRMED">Confirmed</option>
            <option value="REVIEWED">Reviewed</option>
            <option value="DISMISSED">Dismissed</option>
          </select>

          {/* Quick Refresh */}
          <button onClick={fetchIncidents} className="btn btn-secondary" title="Refresh incidents">
            <IconRefresh size={14} />
            <span>Refresh</span>
          </button>

          <span className="font-mono" style={{ fontSize: '0.8rem', color: 'var(--text-dim)', marginLeft: '4px' }}>
            Total: <strong style={{ color: '#fff' }}>{totalCount}</strong> incidents
          </span>
        </div>
      </div>

      {/* ── Timeline Display ── */}
      {loading ? (
        <div style={{ padding: '3rem', textAlign: 'center', color: 'var(--text-muted)' }}>
          Loading incident history...
        </div>
      ) : incidents.length === 0 ? (
        <div
          className="card"
          style={{
            padding: '3rem 2rem',
            textAlign: 'center',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            gap: '0.75rem',
          }}
        >
          <div style={{ background: '#1e293b', padding: '1rem', borderRadius: '50%', color: '#64748b' }}>
            <IconCheckCircle size={32} />
          </div>
          <div style={{ fontWeight: 600, fontSize: '1.1rem', color: '#fff' }}>No incidents recorded yet</div>
          <div style={{ color: 'var(--text-dim)', fontSize: '0.85rem', maxWidth: '420px' }}>
            When suspicious objects are confirmed by the AI pipeline, incidents will automatically be logged here with video evidence.
          </div>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          {Object.entries(groupedIncidents).map(([dateStr, items]) => (
            <div key={dateStr}>
              {/* Date Group Header */}
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.75rem',
                  marginBottom: '0.75rem',
                }}
              >
                <span
                  style={{
                    fontWeight: 700,
                    fontSize: '0.8rem',
                    letterSpacing: '0.06em',
                    color: 'var(--accent-blue)',
                    textTransform: 'uppercase',
                  }}
                >
                  {formatDateLabel(dateStr)}
                </span>
                <div style={{ flex: 1, height: '1px', background: 'var(--border-subtle)' }} />
                <span className="font-mono" style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
                  {items.length} {items.length === 1 ? 'incident' : 'incidents'}
                </span>
              </div>

              {/* Incidents List for this Date */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                {items.map((inc) => {
                  const startTimeStr = inc.start_time
                    ? new Date(inc.start_time).toLocaleTimeString('en-US', { hour12: false })
                    : '---';

                  const objectsList = inc.suspicious_objects || [];
                  const peopleList = inc.recognized_people || [];

                  return (
                    <div
                      key={inc.incident_id}
                      className="card"
                      style={{
                        padding: '1rem 1.25rem',
                        cursor: 'pointer',
                        transition: 'all 0.15s ease',
                        borderLeft: '4px solid #ef4444',
                      }}
                      onClick={() => setSelectedIncident(inc)}
                      onMouseEnter={(e) => (e.currentTarget.style.borderColor = 'var(--border-focus)')}
                      onMouseLeave={(e) => (e.currentTarget.style.borderColor = 'var(--border-subtle)')}
                    >
                      <div
                        style={{
                          display: 'flex',
                          alignItems: 'flex-start',
                          justifyContent: 'space-between',
                          gap: '1rem',
                        }}
                      >
                        {/* Left Details */}
                        <div>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '0.45rem', flexWrap: 'wrap' }}>
                            {inc.input_source === 'uploaded_video' ? (
                              <>
                                <span className="badge badge-purple" style={{ fontSize: '0.7rem' }}>
                                  UPLOADED VIDEO
                                </span>
                                <span className="font-mono" style={{ fontSize: '0.9rem', fontWeight: 700, color: '#38bdf8' }}>
                                  Video Time: {inc.video_time_start || '00:00:00'} {inc.video_time_end ? `→ ${inc.video_time_end}` : ''}
                                </span>
                              </>
                            ) : (
                              <>
                                <span className="font-mono" style={{ fontSize: '0.9rem', fontWeight: 700, color: '#fff' }}>
                                  {startTimeStr}
                                </span>
                                <span className="badge badge-green" style={{ fontSize: '0.7rem' }}>
                                  LIVE WEBCAM
                                </span>
                              </>
                            )}
                            <span className="badge badge-red" style={{ fontSize: '0.7rem' }}>
                              OBJECT SUSPICION
                            </span>
                            <span className="font-mono" style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
                              {inc.incident_id}
                            </span>
                          </div>

                          <div style={{ fontSize: '1rem', fontWeight: 600, color: '#f87171', marginBottom: '0.35rem' }}>
                            {objectsList.join(', ').toUpperCase()} DETECTED
                          </div>

                          {/* People observed & duration */}
                          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '1rem', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                            {inc.input_source === 'uploaded_video' && inc.video_filename && (
                              <span>
                                Video File: <strong style={{ color: '#fff' }}>{inc.video_filename}</strong>
                              </span>
                            )}
                            <span>
                              Duration: <strong style={{ color: '#fff' }}>{inc.duration_seconds}s</strong>
                            </span>
                            <span>
                              People Observed:{' '}
                              <strong style={{ color: '#fff' }}>
                                {peopleList.length > 0 ? peopleList.join(', ') : 'None identified'}
                                {inc.has_unknown_person ? ' (Unknown individual present)' : ''}
                              </strong>
                            </span>
                            {inc.action_at_event && (
                              <span>
                                Scene Action: <strong style={{ color: '#fff' }}>{inc.action_at_event}</strong>
                              </span>
                            )}
                          </div>
                        </div>

                        {/* Right Actions & Badges */}
                        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: '0.5rem' }}>
                          <span
                            className={`badge ${
                              inc.status === 'REVIEWED'
                                ? 'badge-green'
                                : inc.status === 'DISMISSED'
                                ? 'badge-gray'
                                : 'badge-amber'
                            }`}
                          >
                            {inc.status || 'CONFIRMED'}
                          </span>

                          {inc.evidence_available ? (
                            <button
                              onClick={(e) => {
                                e.stopPropagation();
                                onSelectEvidence(inc);
                              }}
                              className="btn btn-secondary btn-sm"
                              style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}
                            >
                              <IconVideo size={13} />
                              <span>View Evidence</span>
                            </button>
                          ) : (
                            <span style={{ fontSize: '0.725rem', color: 'var(--text-dim)' }}>
                              Evidence unavailable
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* ── Incident Details Modal ── */}
      {selectedIncident && (
        <div className="modal-overlay" onClick={() => setSelectedIncident(null)}>
          <div className="modal-container" onClick={(e) => e.stopPropagation()}>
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
                <span className="badge badge-red">INCIDENT DETAILS</span>
                <span className="font-mono" style={{ fontSize: '0.9rem', color: '#fff', fontWeight: 600 }}>
                  {selectedIncident.incident_id}
                </span>
              </div>
              <button
                onClick={() => setSelectedIncident(null)}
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
              {/* Meta Grid */}
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
                  gap: '1rem',
                  background: 'var(--bg-app)',
                  padding: '1rem',
                  borderRadius: '8px',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                    Input Source
                  </div>
                  <div style={{ fontWeight: 600, color: selectedIncident.input_source === 'uploaded_video' ? '#c084fc' : '#34d399' }}>
                    {selectedIncident.input_source === 'uploaded_video' ? 'Uploaded Video' : 'Live Webcam'}
                  </div>
                </div>

                {selectedIncident.input_source === 'uploaded_video' ? (
                  <>
                    <div>
                      <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                        Video File
                      </div>
                      <div className="font-mono" style={{ fontSize: '0.85rem', color: '#fff', wordBreak: 'break-all' }}>
                        {selectedIncident.video_filename || 'video file'}
                      </div>
                    </div>

                    <div>
                      <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                        Video Event Time
                      </div>
                      <div className="font-mono" style={{ fontSize: '0.9rem', fontWeight: 700, color: '#38bdf8' }}>
                        {selectedIncident.video_time_start || '00:00:00'} → {selectedIncident.video_time_end || '...'}
                      </div>
                    </div>
                  </>
                ) : (
                  <div>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                      Start Time
                    </div>
                    <div className="font-mono" style={{ fontSize: '0.85rem', color: '#fff' }}>
                      {selectedIncident.start_time || '---'}
                    </div>
                  </div>
                )}

                <div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                    Duration
                  </div>
                  <div style={{ fontWeight: 600, color: '#fff' }}>
                    {selectedIncident.duration_seconds} seconds
                  </div>
                </div>

                <div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                    Status
                  </div>
                  <div style={{ fontWeight: 600, color: 'var(--accent-blue)' }}>
                    {selectedIncident.status}
                  </div>
                </div>

                {selectedIncident.input_source === 'uploaded_video' && selectedIncident.start_time && (
                  <div>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                      Analysis Processed At
                    </div>
                    <div className="font-mono" style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
                      {selectedIncident.start_time.replace('T', ' ').substring(0, 19)}
                    </div>
                  </div>
                )}
              </div>

              {/* Factual Rationale */}
              <div>
                <h4 style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginBottom: '0.4rem', textTransform: 'uppercase' }}>
                  Factual Determination
                </h4>
                <div
                  style={{
                    background: 'var(--bg-app)',
                    border: '1px solid var(--border-subtle)',
                    padding: '0.85rem 1rem',
                    borderRadius: '6px',
                    color: '#e2e8f0',
                    lineHeight: 1.6,
                    fontSize: '0.875rem',
                  }}
                >
                  {selectedIncident.reason ||
                    'The incident was created because the object detection pipeline identified a suspicious item and the detection remained confirmed for the configured temporal confirmation period.'}
                  {selectedIncident.recognized_people?.length > 0 && (
                    <div style={{ marginTop: '0.5rem', color: '#94a3b8' }}>
                      Individuals observed in scene:{' '}
                      <strong>{selectedIncident.recognized_people.join(', ')}</strong>.
                    </div>
                  )}
                </div>
              </div>

              {/* AI Narrative Summary */}
              {selectedIncident.summary_text && (
                <div>
                  <h4 style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginBottom: '0.4rem', textTransform: 'uppercase' }}>
                    Automated Event Summary
                  </h4>
                  <div
                    style={{
                      background: 'var(--bg-app)',
                      border: '1px solid var(--border-subtle)',
                      padding: '0.85rem 1rem',
                      borderRadius: '6px',
                      color: '#cbd5e1',
                      fontSize: '0.85rem',
                      lineHeight: 1.6,
                    }}
                  >
                    {selectedIncident.summary_text}
                  </div>
                </div>
              )}

              {/* Status Update & Actions */}
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  paddingTop: '0.5rem',
                  borderTop: '1px solid var(--border-subtle)',
                }}
              >
                <div style={{ display: 'flex', gap: '0.5rem' }}>
                  <button
                    onClick={() => handleUpdateStatus(selectedIncident.incident_id, 'REVIEWED')}
                    className="btn btn-secondary btn-sm"
                  >
                    Mark as Reviewed
                  </button>
                  <button
                    onClick={() => handleUpdateStatus(selectedIncident.incident_id, 'DISMISSED')}
                    className="btn btn-secondary btn-sm"
                  >
                    Dismiss
                  </button>
                </div>

                {selectedIncident.evidence_available && (
                  <button
                    onClick={() => {
                      const inc = selectedIncident;
                      setSelectedIncident(null);
                      onSelectEvidence(inc);
                    }}
                    className="btn btn-primary"
                  >
                    <IconVideo size={16} />
                    <span>Watch Evidence Video</span>
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
