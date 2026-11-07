import React, { useState, useEffect, useRef } from 'react';
import Header from './components/Header';
import LiveMonitor from './components/LiveMonitor';
import IncidentTimeline from './components/IncidentTimeline';
import EvidenceLibrary from './components/EvidenceLibrary';
import SystemHealth from './components/SystemHealth';

export default function App() {
  const [activeTab, setActiveTab] = useState('live');
  const [monitoringActive, setMonitoringActive] = useState(false);
  const [telemetry, setTelemetry] = useState(null);
  const [stats, setStats] = useState(null);
  const [recentIncidents, setRecentIncidents] = useState([]);
  const [selectedIncidentForEvidence, setSelectedIncidentForEvidence] = useState(null);
  const [selectedSource, setSelectedSource] = useState('webcam');

  // Switch input source (webcam vs video) & navigate to live tab
  const handleSelectSource = (source) => {
    if (monitoringActive) return;
    setSelectedSource(source);
    if (activeTab !== 'live') {
      setActiveTab('live');
    }
  };

  const wsRef = useRef(null);
  const reconnectTimeoutRef = useRef(null);

  // Fetch engine status & database stats on mount
  const fetchInitialData = async () => {
    try {
      const [statusRes, statsRes, recentRes] = await Promise.all([
        fetch('/api/monitoring/status'),
        fetch('/api/incidents/stats'),
        fetch('/api/incidents?page_size=5'),
      ]);

      if (statusRes.ok) {
        const statusData = await statusRes.json();
        setMonitoringActive(statusData.is_running);
        if (statusData.telemetry) setTelemetry(statusData.telemetry);
      }

      if (statsRes.ok) {
        const statsData = await statsRes.json();
        setStats(statsData);
      }

      if (recentRes.ok) {
        const recentData = await recentRes.json();
        setRecentIncidents(recentData.items || []);
      }
    } catch (e) {
      console.warn('Initial data fetch notice:', e);
    }
  };

  // Toggle monitoring start/stop
  const handleToggleMonitoring = async () => {
    const endpoint = monitoringActive ? '/api/monitoring/stop' : '/api/monitoring/start';
    try {
      const res = await fetch(endpoint, { method: 'POST' });
      if (res.ok) {
        const data = await res.json();
        setMonitoringActive(data.is_running);
        fetchInitialData();
      }
    } catch (e) {
      console.error('Failed to toggle monitoring', e);
    }
  };

  // Jump from timeline or live monitor to evidence player
  const handleViewEvidence = (incident) => {
    setSelectedIncidentForEvidence(incident.incident_id);
    setActiveTab('evidence');
  };

  // Connect to live telemetry WebSocket
  useEffect(() => {
    fetchInitialData();

    const connectWS = () => {
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsUrl = `${protocol}//${window.location.host}/ws/live`;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        // Connected
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (data.type === 'INCIDENT_FINALIZED' || data.type === 'VIDEO_COMPLETED') {
            // Refresh stats and recent incidents when an incident finalizes or video completes
            fetchInitialData();
          } else {
            setTelemetry(data);
            if (typeof data.monitoring_active === 'boolean') {
              setMonitoringActive(data.monitoring_active);
            }
          }
        } catch (e) {}
      };

      ws.onclose = () => {
        reconnectTimeoutRef.current = setTimeout(connectWS, 2000);
      };

      ws.onerror = () => {
        ws.close();
      };
    };

    connectWS();

    return () => {
      if (wsRef.current) wsRef.current.close();
      if (reconnectTimeoutRef.current) clearTimeout(reconnectTimeoutRef.current);
    };
  }, []);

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

  return (
    <div className="app-container">
      {/* ── Top Global Navigation Header ── */}
      <Header
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        monitoringActive={monitoringActive}
        onToggleMonitoring={handleToggleMonitoring}
        telemetry={telemetry}
        stats={stats}
        selectedSource={selectedSource}
        onSelectSource={handleSelectSource}
      />

      {/* ── Main Dynamic Viewport ── */}
      <main className="main-content">
        {activeTab === 'live' && (
          <LiveMonitor
            telemetry={telemetry}
            monitoringActive={monitoringActive}
            onStartMonitoring={handleToggleMonitoring}
            onViewIncident={handleViewEvidence}
            recentIncidents={recentIncidents}
            onRefreshData={fetchInitialData}
            setActiveTab={setActiveTab}
            selectedSource={selectedSource}
            onSelectSource={handleSelectSource}
          />
        )}

        {activeTab === 'timeline' && (
          <IncidentTimeline onSelectEvidence={handleViewEvidence} />
        )}

        {activeTab === 'evidence' && (
          <EvidenceLibrary
            selectedIncidentId={selectedIncidentForEvidence}
            onClearSelected={() => setSelectedIncidentForEvidence(null)}
          />
        )}

        {activeTab === 'health' && (
          <SystemHealth telemetry={telemetry} />
        )}
      </main>
    </div>
  );
}
