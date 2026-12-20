const {useCallback, useEffect, useMemo, useRef, useState} = React;

const API = {
  async request(url, options = {}) {
    const response = await fetch(url, options);
    const type = response.headers.get('content-type') || '';
    const data = type.includes('json') ? await response.json() : await response.text();
    if (!response.ok) throw new Error(data?.error || data || `Request failed (${response.status})`);
    return data;
  },
  get(url) { return this.request(url); },
  post(url, body) {
    return this.request(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  },
  upload(url, body) { return this.request(url, {method:'POST', body}); },
};

const AUTO_NAME = /^(Cluster \d+|Unassigned)$/;
const clamp = (n, min, max) => Math.min(max, Math.max(min, n));
const pretty = value => (value || '').replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase());
const trackParts = key => {
  const i = (key || '').lastIndexOf('__');
  return i < 0 ? ['', ''] : [key.slice(0, i), key.slice(i + 2)];
};
const cropUrl = (key, params = {}) => {
  const [video, tid] = trackParts(key);
  const query = new URLSearchParams(params).toString();
  return `/api/crop/${encodeURIComponent(video)}/${encodeURIComponent(tid)}${query ? `?${query}` : ''}`;
};
const formatDateTime = value => value ? new Intl.DateTimeFormat(undefined, {month:'short', day:'numeric', hour:'numeric', minute:'2-digit'}).format(new Date(value)) : '';
const formatDate = value => value ? new Intl.DateTimeFormat(undefined, {month:'short', day:'numeric', year:'numeric'}).format(new Date(value)) : 'Not available';

function Icon({name, size = 18, strokeWidth = 1.8}) {
  const paths = {
    home: <><path d="M3 10.8 12 3l9 7.8"/><path d="M5.5 9.5V21h13V9.5M9.5 21v-7h5v7"/></>,
    pipeline: <><path d="M3 6h5l2 3h4l2-3h5"/><path d="M3 18h5l2-3h4l2 3h5"/><path d="M12 9v6"/><circle cx="3" cy="6" r="1"/><circle cx="21" cy="6" r="1"/><circle cx="3" cy="18" r="1"/><circle cx="21" cy="18" r="1"/></>,
    review: <><rect x="3" y="5" width="18" height="14" rx="2"/><path d="m10 9 5 3-5 3V9Z"/></>,
    species: <><path d="M20 4c-7.5 0-13 3.7-13 9.2 0 2.8 2.2 5.1 5 5.1 5.5 0 8-6.3 8-14.3Z"/><path d="M4 21c2.8-6.1 7.2-9.8 13.2-13"/></>,
    search: <><circle cx="11" cy="11" r="7"/><path d="m20 20-4-4"/></>,
    settings: <><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.9l.1.1-2.8 2.8-.1-.1a1.7 1.7 0 0 0-1.9-.3 1.7 1.7 0 0 0-1 1.6v.2h-4V21a1.7 1.7 0 0 0-1-1.6 1.7 1.7 0 0 0-1.9.3l-.1.1L4.2 17l.1-.1a1.7 1.7 0 0 0 .3-1.9A1.7 1.7 0 0 0 3 14H2.8v-4H3a1.7 1.7 0 0 0 1.6-1 1.7 1.7 0 0 0-.3-1.9L4.2 7 7 4.2l.1.1A1.7 1.7 0 0 0 9 4.6a1.7 1.7 0 0 0 1-1.6v-.2h4V3a1.7 1.7 0 0 0 1 1.6 1.7 1.7 0 0 0 1.9-.3l.1-.1L19.8 7l-.1.1a1.7 1.7 0 0 0-.3 1.9 1.7 1.7 0 0 0 1.6 1h.2v4H21a1.7 1.7 0 0 0-1.6 1Z"/></>,
    chevron: <path d="m9 18 6-6-6-6"/>,
    down: <path d="m6 9 6 6 6-6"/>,
    check: <path d="m5 12 4 4L19 6"/>,
    close: <path d="M6 6l12 12M18 6 6 18"/>,
    alert: <><path d="M12 3 2.8 20h18.4L12 3Z"/><path d="M12 9v4M12 17h.01"/></>,
    upload: <><path d="M12 16V4m0 0L7 9m5-5 5 5"/><path d="M4 16v4h16v-4"/></>,
    play: <path d="m8 5 11 7-11 7V5Z"/>,
    eye: <><path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12Z"/><circle cx="12" cy="12" r="2.5"/></>,
    eyeOff: <><path d="m3 3 18 18"/><path d="M10.6 6.2A11 11 0 0 1 12 6c6.5 0 10 6 10 6a17 17 0 0 1-2.1 2.9M6.6 6.6C3.6 8.4 2 12 2 12s3.5 6 10 6a10 10 0 0 0 4-.8"/></>,
    more: <><circle cx="5" cy="12" r="1" fill="currentColor"/><circle cx="12" cy="12" r="1" fill="currentColor"/><circle cx="19" cy="12" r="1" fill="currentColor"/></>,
    grid: <><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/></>,
    list: <><path d="M9 6h12M9 12h12M9 18h12"/><circle cx="4" cy="6" r="1"/><circle cx="4" cy="12" r="1"/><circle cx="4" cy="18" r="1"/></>,
    export: <><path d="M12 3v12m0 0 4-4m-4 4-4-4"/><path d="M4 18v3h16v-3"/></>,
    help: <><circle cx="12" cy="12" r="9"/><path d="M9.8 9a2.3 2.3 0 1 1 3.6 1.9c-.9.6-1.4 1-1.4 2.1M12 17h.01"/></>,
    plus: <path d="M12 5v14M5 12h14"/>,
    arrow: <path d="M5 12h14m-5-5 5 5-5 5"/>,
    history: <><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5M12 7v5l3 2"/></>,
  };
  return <svg className="icon" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={strokeWidth} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name] || paths.alert}</svg>;
}

function Badge({tone = 'neutral', children, dot = false}) {
  return <span className={`badge badge-${tone}`}>{dot && <i />}{children}</span>;
}

function Button({variant = 'secondary', icon, children, className = '', ...props}) {
  return <button type="button" className={`button button-${variant} ${className}`} {...props}>{icon && <Icon name={icon} size={16}/>}<span>{children}</span></button>;
}

function EmptyState({icon = 'species', title, body, action}) {
  return <div className="empty-state"><span className="empty-icon"><Icon name={icon} size={24}/></span><h3>{title}</h3><p>{body}</p>{action}</div>;
}

function Toast({toast, onClose, onUndo}) {
  // Label changes stay up longer so there's time to undo them
  useEffect(() => { if (!toast) return; const id = setTimeout(onClose, toast.historyId ? 10000 : 4500); return () => clearTimeout(id); }, [toast]);
  if (!toast) return null;
  return <div className={`toast ${toast.error ? 'toast-error' : ''} ${toast.warn ? 'toast-warn' : ''}`} role="status"><span className="toast-symbol"><Icon name={toast.error || toast.warn ? 'alert' : 'check'} size={16}/></span><div><strong>{toast.error ? 'Something went wrong' : (toast.title || 'Saved')}</strong><p>{toast.error || toast.text}</p>{toast.historyId && onUndo && <button className="text-button toast-undo" onClick={() => onUndo(toast.historyId)}>Undo</button>}</div><button className="icon-button" onClick={onClose} aria-label="Dismiss"><Icon name="close" size={15}/></button></div>;
}

function ConnectionPills({connections}) {
  if (!connections) return null;
  return <div className="connection-pills" aria-label="Connection status">{['backend','dropbox','tator','models'].map(id => {
    const item = connections[id] || {};
    const ready = ['connected','ready'].includes(item.status);
    const warning = ['configured','download_required'].includes(item.status);
    return <span key={id} className={ready?'ready':warning?'warning':'offline'} title={`${item.label || pretty(id)}: ${pretty(item.status || 'unknown')}`}><i/>{item.label || pretty(id)}</span>;
  })}</div>;
}

function TopNav({view, setView, deployments, currentDeployment, onDeploymentChange, openSettings, openHelp, connections}) {
  const tabs = [
<<<<<<< HEAD
    ['home', 'Homepage', 'home'], ['pipeline', 'Pipeline', 'pipeline'], ['review', 'Review', 'review'], ['species', 'Species', 'species'], ['training', 'Training', 'history'],
=======
    ['home', 'Homepage', 'home'], ['pipeline', 'Detection Pipeline', 'pipeline'], ['review', 'Cluster Review', 'review'], ['species', 'Species', 'species'],
>>>>>>> 39fef3d (Add UI improvements and Tator export path)
  ];
  return <header className="top-nav">
    <nav aria-label="Primary navigation">{tabs.map(([id, label, icon]) => <button key={id} className={view === id ? 'active' : ''} onClick={() => setView(id)}><Icon name={icon} size={17}/>{label}</button>)}</nav>
    <div className="global-tools">
      <ConnectionPills connections={connections}/>
      <label className="deployment-picker"><span>Deployment</span><select value={currentDeployment} onChange={e => onDeploymentChange(e.target.value)} aria-label="Deployment">{deployments.map(d => <option value={d.deployment_id} key={d.deployment_id}>{d.deployment_id}</option>)}</select><Icon name="down" size={13}/></label>
      <button className="icon-button" onClick={openHelp} aria-label="Keyboard shortcuts"><Icon name="help"/></button>
      <button className="icon-button" onClick={openSettings} aria-label="Settings"><Icon name="settings"/></button>
    </div>
  </header>;
}

function Metric({label, value, detail, accent}) {
  return <div className="metric"><span>{label}</span><strong className={accent ? `text-${accent}` : ''}>{value}</strong>{detail && <small>{detail}</small>}</div>;
}

function Progress({value, label}) {
  return <div className="progress-wrap"><div className="progress-label"><span>{label}</span><strong>{Math.round(value)}%</strong></div><div className="progress"><i style={{width:`${clamp(value, 0, 100)}%`}}/></div></div>;
}

function PipelineStrip({pipeline, videos, expanded, setExpanded}) {
  const active = pipeline?.current_stage;
  const hasData = videos.length > 0;
  const hasErrors = !!pipeline?.errors?.length;
  const definitions = [
    ['Video Ingestion', ['starting','downloading','resizing']],
    ['Detection', ['detecting']],
    ['Tracking', ['cropping']],
    ['Clustering', ['embedding']],
    ['Classification', ['done']],
  ];
  const activeIndex = definitions.findIndex(([, stages]) => stages.includes(active));
  return <section className="surface pipeline-card">
    <div className="section-heading"><div><span className="eyebrow">Processing</span><h2>Detection pipeline progress</h2></div><button className="text-button" onClick={() => setExpanded(!expanded)}>{expanded ? 'Hide details' : 'View details'} <Icon name={expanded ? 'down' : 'chevron'} size={14}/></button></div>
    <div className="pipeline-strip">{definitions.map(([name], i) => {
      let status = hasData && !pipeline?.running ? 'complete' : 'pending';
      if (pipeline?.running) status = i < activeIndex ? 'complete' : i === activeIndex ? 'active' : 'pending';
      if (hasErrors && !pipeline?.running && i === Math.max(activeIndex, 0)) status = 'failed';
      return <React.Fragment key={name}><div className={`pipeline-stage ${status}`}><span>{status === 'complete' ? <Icon name="check" size={13}/> : i + 1}</span><div><strong>{name}</strong><small>{pretty(status)}</small></div></div>{i < definitions.length - 1 && <i className={`pipeline-line ${status === 'complete' ? 'complete' : ''}`}/>}</React.Fragment>;
    })}</div>
    {expanded && <div className="pipeline-details">
      <div><span>Current mission</span><strong>{pipeline?.mission_id || 'No active run'}</strong></div>
      <div><span>Videos processed</span><strong>{pipeline?.videos_done || 0} of {pipeline?.videos_total || videos.length}</strong></div>
      <div><span>Tracks found</span><strong>{pipeline?.tracks_found || 0}</strong></div>
      <div><span>Status</span><strong>{pipeline?.running ? `Processing ${pipeline.current_video || 'mission'}` : hasErrors ? 'Needs attention' : 'Ready'}</strong></div>
      {hasErrors && <details><summary>Processing errors ({pipeline.errors.length})</summary><pre>{pipeline.errors.map(e => `${e.video}: ${e.error}`).join('\n')}</pre></details>}
    </div>}
  </section>;
}

function HomePage({state, videos, species, classifier, versions, pipeline, mission, onContinue, onImport, onSpecies, onRetrain, onTraining}) {
  const reviewed = videos.filter(v => v.status === 'approved').length;
  const processed = videos.filter(v => v.status !== 'pending').length;
  const confirmed = species.filter(s => s.verificationStatus === 'verified');
  const identified = species.filter(s => s.trackCount > 0);
  const unidentifiedTracks = Object.values(state?.clusters || {}).filter(c => AUTO_NAME.test(c.name || '')).reduce((n,c) => n + (c.track_keys?.length || 0), 0);
  const completion = videos.length ? reviewed / videos.length * 100 : 0;
  const [pipelineOpen, setPipelineOpen] = useState(false);
  const [modelOpen, setModelOpen] = useState(false);
  return <main className="page home-page">
    <div className="page-intro"><div><span className="eyebrow">Research overview</span><h1>{mission || 'Marine species workspace'}</h1><p>{videos.length ? `${videos.length} indexed videos in the selected deployment` : 'Import footage to begin a new research mission.'}</p></div><Button variant="secondary" icon="upload" onClick={onImport}>Import footage</Button></div>
    <section className="surface overview-card">
      <div className="overview-copy"><span className="eyebrow">Deployment overview</span><h2>{mission || 'No mission selected'}</h2><p>Review progress is saved automatically across this deployment.</p></div>
      <div className="metric-row"><Metric label="Total videos" value={videos.length}/><Metric label="Videos processed" value={processed}/><Metric label="Videos reviewed" value={reviewed}/><Metric label="Confirmed taxa" value={confirmed.length}/></div>
      <div className="overview-action"><Progress value={completion} label="Cluster review completion"/><Button variant="primary" icon="arrow" disabled={!videos.length} onClick={onContinue}>Continue Cluster Review</Button></div>
    </section>
    <PipelineStrip pipeline={pipeline} videos={videos} expanded={pipelineOpen} setExpanded={setPipelineOpen}/>
    <div className="home-grid">
      <section className="surface insights-card"><div className="section-heading"><div><span className="eyebrow">Research insights</span><h2>Observed taxa</h2></div><button className="text-button" onClick={() => onSpecies()}>Open library <Icon name="arrow" size={14}/></button></div>
        <div className="insight-summary"><div><strong>{identified.length}</strong><span>identified labels</span></div><div><strong>{confirmed.length}</strong><span>human verified</span></div><div><strong>{unidentifiedTracks}</strong><span>unidentified tracks</span></div></div>
        <div className="taxa-list">{identified.slice(0,5).map((taxon, i) => <button key={taxon.id} onClick={() => onSpecies(taxon.id)}><span className="taxa-rank">{String(i+1).padStart(2,'0')}</span><span className="mini-crop">{taxon.representative ? <img src={cropUrl(taxon.representative, {deployment:taxon.representativeDeployment, mission:taxon.representativeMission})}/> : <Icon name="species" size={17}/>}</span><span><strong><i>{taxon.name}</i></strong><small>{taxon.trackCount} confirmed/associated tracks</small></span><Badge tone={taxon.verificationStatus === 'verified' ? 'success' : 'warning'}>{taxon.verificationStatus === 'verified' ? 'Verified' : 'Needs verification'}</Badge></button>)}</div>
        {!identified.length && <EmptyState title="No taxa identified yet" body="Confirmed and corrected classifications will appear here."/>}
      </section>
      <section className="surface model-card"><div className="section-heading"><div><span className="eyebrow">Model status</span><h2>Classifier v{classifier?.version || versions?.current || 1}</h2></div><Badge dot tone={classifier?.state === 'training' ? 'info' : 'success'}>{classifier?.state === 'training' ? 'Training' : 'Deployed'}</Badge></div>
        <dl className="status-list"><div><dt>Supported taxa</dt><dd>{classifier?.n_classes ?? 'Not reported'}</dd></div><div><dt>Verified training examples</dt><dd>{species.reduce((n,s) => n + (s.trainingExamples || 0), 0)}</dd></div><div><dt>Awaiting training</dt><dd>{species.filter(s => s.trainingStatus === 'Pending training').length}</dd></div><div><dt>Most recent update</dt><dd>{formatDate(versions?.versions?.[0]?.created_at)}</dd></div><div><dt>Validation performance</dt><dd>Not available</dd></div></dl>
        <button className="text-button training-link" onClick={onTraining}>View training history <Icon name="arrow" size={14}/></button><button className="details-toggle" onClick={() => setModelOpen(!modelOpen)}>Model Details <Icon name="down" size={14}/></button>
        {modelOpen && <div className="model-details"><p>{classifier?.message || 'The deployed classifier is ready.'}</p><div className="version-list">{(versions?.versions || []).slice(0,4).map(v => <div key={v.version}><span>v{v.version}</span><p>{v.reason || 'Model version'}</p><small>{formatDate(v.created_at)}</small></div>)}</div><Button variant="secondary" onClick={onRetrain}>Retrain with verified examples</Button></div>}
      </section>
    </div>
  </main>;
}

const PIPELINE_PHASES = ['starting', 'downloading', 'resizing', 'detecting', 'cropping', 'embedding', 'done'];

function RunConfirmation({plan, busy, onClose, onConfirm}) {
  if (!plan) return null;
  return <div className="modal-backdrop" onMouseDown={e=>e.target===e.currentTarget&&!busy&&onClose()}><div className="modal run-confirmation" role="dialog" aria-modal="true" aria-label="Confirm detection run"><div className="modal-header"><div><span className="eyebrow">Ready to process</span><h2>Confirm detection run</h2></div><button className="icon-button" disabled={busy} onClick={onClose}><Icon name="close"/></button></div><div className="run-confirm-grid"><div><span>Deployment</span><strong>{plan.deployment_id}</strong></div><div><span>Mission</span><strong>{plan.mission_id}</strong></div><div><span>Source</span><strong>{pretty(plan.source_type)}</strong></div><div><span>Video range</span><strong>{plan.selected_count} selected</strong></div><div><span>To process</span><strong>{plan.queued_count}</strong></div><div><span>Already complete</span><strong>{plan.skipped_count}</strong></div></div><div className="preflight-checks">{(plan.checks||[]).map(check=><div key={check.id} className={check.status}><span>{check.status==='ready'?<Icon name="check" size={14}/>:<Icon name="alert" size={14}/>}</span><div><strong>{check.label}</strong><small>{check.detail}</small></div></div>)}</div><div className="preservation-note"><Icon name="history" size={17}/><span>Existing classifications and researcher corrections remain in <span className="mono">state.json</span>. Completed videos are skipped.</span></div><div className="modal-footer"><span/><div><Button variant="ghost" disabled={busy} onClick={onClose}>Cancel</Button><Button variant="primary" icon="play" disabled={busy||!plan.ok} onClick={onConfirm}>{busy?'Starting…':'Start detection'}</Button></div></div></div></div>;
}

function PipelinePage({deployments, currentDeployment, currentMission, videos, state, pipeline, setPipeline, onRefresh, onReviewResults, onToast}) {
  const [status, setStatus] = useState(pipeline);
  const [log, setLog] = useState([]);
  const [processedMissions, setProcessedMissions] = useState([]);
  const [sourceInfo, setSourceInfo] = useState({local_video_root:null, dropbox_configured:true});
  const [sourceVideos, setSourceVideos] = useState([]);
  const [sourceVideosLoading, setSourceVideosLoading] = useState(false);
  const [uploadingVideos, setUploadingVideos] = useState(false);
  const [uploadedVideoCount, setUploadedVideoCount] = useState(0);
  const [preflight, setPreflight] = useState(null);
  const [checkingSetup, setCheckingSetup] = useState(false);
  const [confirmPlan, setConfirmPlan] = useState(null);
  const [startingPipeline, setStartingPipeline] = useState(false);
  const [runHistory, setRunHistory] = useState([]);
  const [config, setConfig] = useState({
    deployment_id: currentDeployment || '', new_deployment_id: '', source_type: 'dropbox', source_root: '',
    mission_id: currentMission || '', mission_path: '', start_from: '', end_at: '', conf_threshold: .15,
    iou_threshold: .70, min_track_len: 3, crops_per_track: 3,
  });
  const [selectedPreview, setSelectedPreview] = useState(() => state?.current_video || videos.find(v=>v.status!=='pending')?.name || videos[0]?.name || '');
  const [previewTracks, setPreviewTracks] = useState([]);
  const [showOverlay, setShowOverlay] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [startError, setStartError] = useState('');
  const [stopRequested, setStopRequested] = useState(false);
  const logRef = useRef(null);
  const completedRef = useRef(false);
  const localPickerRef = useRef(null);

  useEffect(() => { setStatus(pipeline); }, [pipeline]);
  useEffect(() => { if (currentDeployment && !config.deployment_id) setConfig(p=>({...p,deployment_id:currentDeployment})); }, [currentDeployment]);
  useEffect(() => { if (currentMission && !config.mission_id) setConfig(p=>({...p,mission_id:currentMission})); }, [currentMission]);
  useEffect(() => { API.get('/api/video-sources').then(setSourceInfo).catch(()=>{}); }, []);

  const isNewDeployment = config.deployment_id === '__new__';
  const effectiveDeploymentId = isNewDeployment ? config.new_deployment_id.trim() : config.deployment_id;
  const selectedDeployment = deployments.find(d=>d.deployment_id===config.deployment_id);
  const sourceType = isNewDeployment ? config.source_type : (selectedDeployment?.source_type || 'dropbox');
  const sourceRoot = isNewDeployment ? config.source_root : (selectedDeployment?.source_root || '');

  const refreshStatus = useCallback(async () => {
    try {
      const [nextStatus, nextLog] = await Promise.all([API.get('/api/pipeline/status'), API.get('/api/pipeline/log')]);
      setStatus(nextStatus); setPipeline(nextStatus); setLog(nextLog.lines || []);
    } catch (error) { setStartError(error.message); }
  }, [setPipeline]);

  useEffect(() => { refreshStatus(); }, [refreshStatus]);
  useEffect(() => {
    if (!status?.running) return;
    const id = setInterval(refreshStatus, 1500);
    return () => clearInterval(id);
  }, [status?.running, refreshStatus]);
  useEffect(() => {
    if (!status?.running) setStopRequested(false);
    if (status?.current_stage === 'done' && !completedRef.current) {
      completedRef.current = true;
      onRefresh().catch(()=>{});
    }
    if (status?.running) completedRef.current = false;
  }, [status?.running, status?.current_stage]);
  useEffect(() => {
    if (!effectiveDeploymentId) return setProcessedMissions([]);
    API.get(`/api/pipeline/missions?deployment_id=${encodeURIComponent(effectiveDeploymentId)}`).then(setProcessedMissions).catch(()=>setProcessedMissions([]));
  }, [effectiveDeploymentId, status?.current_stage]);
  useEffect(() => {
    if (!effectiveDeploymentId || !config.mission_id.trim()) return setRunHistory([]);
    API.get(`/api/pipeline/runs?deployment_id=${encodeURIComponent(effectiveDeploymentId)}&mission_id=${encodeURIComponent(config.mission_id.trim())}`).then(data=>setRunHistory(data.runs||[])).catch(()=>setRunHistory([]));
  }, [effectiveDeploymentId, config.mission_id, status?.current_stage]);
  useEffect(() => { setPreflight(null); }, [effectiveDeploymentId, config.mission_id, config.mission_path, config.start_from, config.end_at, sourceType, sourceRoot, config.conf_threshold, config.iou_threshold, config.min_track_len, config.crops_per_track]);
  useEffect(() => {
    const missionId = config.mission_id.trim();
    if (!missionId || !effectiveDeploymentId || (isNewDeployment && !sourceRoot)) {
      if (!uploadedVideoCount) setSourceVideos([]);
      return;
    }
    const timer = setTimeout(async () => {
      setSourceVideosLoading(true);
      try {
        const result = await API.post('/api/pipeline/source-videos', {
          deployment_id: effectiveDeploymentId, mission_id: missionId,
          source_type: sourceType, source_root: sourceRoot, mission_path: config.mission_path,
        });
        setSourceVideos(result.videos || []);
        setConfig(previous => ({
          ...previous,
          start_from: previous.start_from && !(result.videos || []).includes(previous.start_from) ? '' : previous.start_from,
          end_at: previous.end_at && !(result.videos || []).includes(previous.end_at) ? '' : previous.end_at,
        }));
      } catch (_) { setSourceVideos([]); }
      finally { setSourceVideosLoading(false); }
    }, 250);
    return () => clearTimeout(timer);
  }, [effectiveDeploymentId, config.mission_id, config.mission_path, sourceType, sourceRoot, isNewDeployment, uploadedVideoCount]);
  useEffect(() => { if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight; }, [log]);
  useEffect(() => {
    if (!selectedPreview) return setPreviewTracks([]);
    API.get(`/api/video/${encodeURIComponent(selectedPreview)}/tracks`).then(setPreviewTracks).catch(()=>setPreviewTracks([]));
  }, [selectedPreview, state]);
  useEffect(() => {
    if (!videos.some(v=>v.name===selectedPreview)) setSelectedPreview(state?.current_video || videos.find(v=>v.status!=='pending')?.name || videos[0]?.name || '');
  }, [videos, state]);

  const checkSetup = async () => {
    setCheckingSetup(true); setStartError('');
    try {
      const plan = await API.post('/api/pipeline/preflight', {...config, deployment_id:effectiveDeploymentId});
      setPreflight(plan); return plan;
    } catch(error) { setPreflight(null); setStartError(error.message); return null; }
    finally { setCheckingSetup(false); }
  };
  const requestStart = async () => {
    const plan = preflight || await checkSetup();
    if (plan) setConfirmPlan(plan);
  };
  const startPipeline = async () => {
    setStartError('');
    if (!effectiveDeploymentId || !config.mission_id.trim()) return;
    setStartingPipeline(true);
    try {
      await API.post('/api/pipeline/start', {...config, deployment_id:effectiveDeploymentId});
      if (isNewDeployment) setConfig(p=>({...p,deployment_id:effectiveDeploymentId,new_deployment_id:''}));
      setConfirmPlan(null); setPreflight(null);
      await onRefresh(); await refreshStatus();
      onToast({title:'Pipeline started',text:'Video ingestion and detection are running in the background.'});
    } catch(error) { setStartError(error.message); }
    finally { setStartingPipeline(false); }
  };
  const changeSourceType = value => {
    setSourceVideos([]); setUploadedVideoCount(0);
    setConfig(previous => ({...previous, source_type:value, source_root:'', mission_path:'', start_from:'',end_at:''}));
    if (value === 'local') requestAnimationFrame(() => localPickerRef.current?.click());
  };
  const uploadLocalVideos = async event => {
    const files = [...(event.target.files || [])];
    event.target.value = '';
    if (!files.length) return;
    setUploadingVideos(true); setStartError('');
    try {
      const body = new FormData(); files.forEach(file => body.append('videos', file, file.name));
      const result = await API.upload('/api/pipeline/local-upload', body);
      setSourceVideos(result.videos || []); setUploadedVideoCount(result.n_videos || files.length);
      setConfig(previous => ({...previous, source_type:'local', source_root:result.source_root,
        mission_path:result.mission_path, start_from:(result.videos || [])[0] || '',end_at:''}));
      onToast({title:'Local videos ready', text:`${result.n_videos || files.length} video${(result.n_videos || files.length)===1?'':'s'} added to the detection pipeline.`});
    } catch(error) { setStartError(error.message); }
    finally { setUploadingVideos(false); }
  };
  const stopPipeline = async () => {
    setStopRequested(true);
    try { await API.post('/api/pipeline/stop',{}); await refreshStatus(); }
    catch(error) { setStartError(error.message); setStopRequested(false); }
  };

  const running = !!status?.running;
  const done = status?.current_stage === 'done';
  const overallProgress = status?.videos_total ? status.videos_done/status.videos_total*100 : 0;
  const phaseIndex = PIPELINE_PHASES.indexOf(status?.current_stage);
  const stageDefinitions = [
    {name:'Video ingestion', phases:['starting','downloading','resizing']},
    {name:'Detection & tracking', phases:['detecting']},
    {name:'Crop extraction', phases:['cropping']},
    {name:'Embedding', phases:['embedding']},
    {name:'Cluster review ready', phases:['done']},
  ];
  const stageState = definition => {
    if (!status?.current_stage) return 'pending';
    if (done) return 'complete';
    const indexes = definition.phases.map(p=>PIPELINE_PHASES.indexOf(p));
    if (indexes.includes(phaseIndex)) return status?.errors?.length && !running ? 'failed' : 'active';
    return phaseIndex > Math.max(...indexes) ? 'complete' : 'pending';
  };
  const clusterMap = state?.clusters || {};
  const previewStatus = videos.find(v=>v.name===selectedPreview);
  const canReview = !!(status?.mission_id || config.mission_id || currentMission);
  const startIndex = config.start_from ? sourceVideos.indexOf(config.start_from) : 0;
  const endIndex = config.end_at ? sourceVideos.indexOf(config.end_at) : sourceVideos.length-1;
  const rangeCount = sourceVideos.length && startIndex >= 0 && endIndex >= startIndex ? endIndex-startIndex+1 : 0;

  return <main className="pipeline-page">
    <aside className={`pipeline-config-panel ${running?'running':''}`}>
      <div className="pipeline-panel-title"><span className="eyebrow">Detection pipeline</span><h1>Detection run</h1><p>Uses the existing YOLO-World, ByteTrack and BioCLIP processing stack.</p></div>
      {running&&status?.plan&&<div className="active-run-plan"><span>Active run</span><strong>{status.plan.mission_id}</strong><small>{status.plan.queued_count} videos · {pretty(status.plan.source_type)}</small></div>}
      <div className="pipeline-config-scroll">
        <label className="field"><span>Deployment</span><select value={config.deployment_id} disabled={running} onChange={e=>setConfig(p=>({...p,deployment_id:e.target.value}))}><option value="" disabled>Select deployment…</option>{deployments.map(d=><option key={d.deployment_id} value={d.deployment_id}>{d.deployment_id} · {d.source_type==='local'?'Local':'Dropbox'}</option>)}<option value="__new__">New deployment…</option></select></label>
        {isNewDeployment && <div className="pipeline-new-deployment"><label className="field"><span>Deployment name</span><input value={config.new_deployment_id} disabled={running} onChange={e=>setConfig(p=>({...p,new_deployment_id:e.target.value.replace(/[^A-Za-z0-9_-]/g,'')}))} placeholder="e.g. Reef_Survey_2026"/></label><div className="field"><span>Video source</span><div className="source-choice"><button className={config.source_type==='dropbox'?'active':''} disabled={running} onClick={()=>changeSourceType('dropbox')}><Icon name="upload" size={16}/><span><strong>Dropbox</strong><small>Connected mission folder</small></span></button><button className={config.source_type==='local'?'active':''} disabled={running} onClick={()=>changeSourceType('local')}><Icon name="review" size={16}/><span><strong>Local computer</strong><small>Choose videos now</small></span></button></div></div>{config.source_type==='local'?<div className="local-video-picker"><input ref={localPickerRef} type="file" accept="video/mp4,video/quicktime,.mp4,.mov" multiple onChange={uploadLocalVideos}/><Button variant="secondary" icon="upload" onClick={()=>localPickerRef.current?.click()} disabled={running||uploadingVideos}>{uploadingVideos?'Uploading…':uploadedVideoCount?'Change videos':'Choose videos'}</Button><span>{uploadedVideoCount?`${uploadedVideoCount} video${uploadedVideoCount===1?'':'s'} selected`:'Select one or more videos from this computer'}</span></div>:<label className="field"><span>Dropbox root</span><input value={config.source_root} disabled={running} onChange={e=>setConfig(p=>({...p,source_root:e.target.value,start_from:'',end_at:''}))} placeholder="/DeploymentRoot"/></label>}{config.source_type==='dropbox'&&!sourceInfo.dropbox_configured&&<div className="inline-alert"><Icon name="alert" size={16}/><span>Dropbox credentials are not configured on this machine.</span></div>}</div>}
        <label className="field"><span>Mission ID</span><input list="pipeline-mission-ids" value={config.mission_id} disabled={running} onChange={e=>setConfig(p=>({...p,mission_id:e.target.value.replace(/[^A-Za-z0-9_-]/g,''),start_from:'',end_at:''}))} placeholder="Type or choose a mission ID"/><datalist id="pipeline-mission-ids">{processedMissions.map(m=><option key={m.mission_id} value={m.mission_id}/>)}</datalist></label>
        <div className="pipeline-video-range"><label className="field"><span>Start video</span><select value={config.start_from} disabled={running||sourceVideosLoading||!sourceVideos.length} onChange={e=>setConfig(p=>({...p,start_from:e.target.value,end_at:p.end_at&&sourceVideos.indexOf(p.end_at)<sourceVideos.indexOf(e.target.value)?'':p.end_at}))}><option value="">{sourceVideosLoading?'Loading videos…':'First video'}</option>{sourceVideos.map(name=><option key={name} value={name}>{name}</option>)}</select></label><label className="field"><span>End video <small>optional</small></span><select value={config.end_at} disabled={running||sourceVideosLoading||!sourceVideos.length} onChange={e=>setConfig(p=>({...p,end_at:e.target.value}))}><option value="">Last video</option>{sourceVideos.map((name,index)=><option key={name} value={name} disabled={index<Math.max(startIndex,0)}>{name}</option>)}</select></label>{rangeCount>0&&<div className="range-summary"><strong>{rangeCount}</strong><span>of {sourceVideos.length} videos selected</span></div>}</div>
        <label className="field"><span>Preview video</span><select value={selectedPreview} onChange={e=>setSelectedPreview(e.target.value)} disabled={!videos.length}><option value="">No processed videos</option>{videos.map(v=><option key={v.name} value={v.name}>{v.name} · {v.track_count} tracks</option>)}</select></label>
        <details className="pipeline-settings" open={false}><summary>Advanced settings <Icon name="down" size={15}/></summary><div className="pipeline-settings-body"><label className="field"><span>{sourceType==='local'?'Video folder':'Dropbox path'} <small>optional</small></span><input value={config.mission_path} disabled={running||uploadedVideoCount>0} onChange={e=>setConfig(p=>({...p,mission_path:e.target.value,start_from:''}))} placeholder={sourceType==='local'?'{mission_id}/Video':`${sourceRoot||'/DeploymentRoot'}/{mission_id}/Video`}/></label><div className="pipeline-range"><label><span>Detection confidence</span><output>{config.conf_threshold.toFixed(2)}</output></label><input type="range" min=".01" max=".9" step=".01" value={config.conf_threshold} disabled={running} onChange={e=>setConfig(p=>({...p,conf_threshold:+e.target.value}))}/></div><div className="pipeline-range"><label><span>Tracking IoU threshold</span><output>{config.iou_threshold.toFixed(2)}</output></label><input type="range" min=".1" max=".9" step=".05" value={config.iou_threshold} disabled={running} onChange={e=>setConfig(p=>({...p,iou_threshold:+e.target.value}))}/></div><div className="pipeline-number-grid"><label className="field"><span>Minimum track length</span><input type="number" min="1" max="20" value={config.min_track_len} disabled={running} onChange={e=>setConfig(p=>({...p,min_track_len:+e.target.value}))}/></label><label className="field"><span>Crops per track</span><input type="number" min="1" max="5" value={config.crops_per_track} disabled={running} onChange={e=>setConfig(p=>({...p,crops_per_track:+e.target.value}))}/></label></div></div></details>
        {preflight&&<div className="preflight-summary"><div><Icon name="check" size={15}/><span><strong>Setup ready</strong><small>{preflight.queued_count} videos will run; {preflight.skipped_count} complete videos will be skipped.</small></span></div><button className="text-button" onClick={checkSetup}>Check again</button></div>}
        {startError&&<div className="inline-alert pipeline-error"><Icon name="alert" size={16}/><span>{startError}</span></div>}
      </div>
      <div className="pipeline-run-actions">{running?<Button variant="danger" onClick={stopPipeline} disabled={stopRequested}>{stopRequested?'Stopping after current video…':'Stop after current video'}</Button>:<><Button variant="secondary" onClick={checkSetup} disabled={!effectiveDeploymentId||!config.mission_id.trim()||uploadingVideos||checkingSetup}>{checkingSetup?'Checking…':'Check setup'}</Button><Button variant="primary" icon="play" onClick={requestStart} disabled={!effectiveDeploymentId||!config.mission_id.trim()||uploadingVideos||checkingSetup}>Review &amp; Run</Button></>}<small>Completed videos are skipped automatically; saved cluster-review annotations remain in state.json.</small></div>
    </aside>

    <section className="pipeline-workspace">
      <header className="pipeline-workspace-header"><div><span className="eyebrow">Automated processing</span><h1>{status?.mission_id || config.mission_id || 'Detection pipeline monitor'}</h1></div><div><Badge dot tone={running?'info':done?'success':status?.errors?.length?'error':'neutral'}>{running?'Running':done?'Complete':status?.errors?.length?'Needs attention':'Idle'}</Badge><Button variant="secondary" icon="review" disabled={!canReview} onClick={()=>onReviewResults(effectiveDeploymentId||currentDeployment,status?.mission_id||config.mission_id||currentMission,selectedPreview)}>Cluster Review</Button></div></header>
      <div className="pipeline-workspace-scroll">
        <section className="surface pipeline-stage-card"><div className="pipeline-stage-header"><div><span className="eyebrow">Live workflow</span><h2>Processing progress</h2></div><Progress value={overallProgress} label={`${status?.videos_done||0} of ${status?.videos_total||0} videos`}/></div><div className="pipeline-stage-list">{stageDefinitions.map((definition,index)=>{const phase=stageState(definition);return <React.Fragment key={definition.name}><div className={`pipeline-stage-item ${phase}`}><span>{phase==='complete'?<Icon name="check" size={14}/>:phase==='failed'?<Icon name="alert" size={14}/>:index+1}</span><div><strong>{definition.name}</strong></div></div>{index<stageDefinitions.length-1&&<i className={`pipeline-stage-connector ${phase==='complete'?'complete':''}`}/>}</React.Fragment>})}</div>{status?.current_video&&<div className="pipeline-current-video"><div><span>Currently processing</span><strong className="mono">{status.current_video}</strong></div>{status.frame_progress&&<div><span>Frame progress</span><strong className="mono">{status.frame_progress.current.toLocaleString()} / {status.frame_progress.total.toLocaleString()}</strong></div>}<div><span>Active stage</span><strong>{pretty(status.current_stage)}</strong></div></div>}</section>
        <div className="pipeline-main-grid">
          <section className="surface pipeline-preview-card"><div className="pipeline-card-heading"><div><span className="eyebrow">Detection results</span><h2>{selectedPreview||'Video preview'}</h2></div><div>{previewStatus&&<Badge tone={previewStatus.status==='approved'?'success':previewStatus.status==='processed'?'info':'neutral'}>{pretty(previewStatus.status)}</Badge>}<button className={`icon-button ${showOverlay?'active':''}`} onClick={()=>setShowOverlay(!showOverlay)} aria-label="Toggle bounding boxes"><Icon name={showOverlay?'eye':'eyeOff'}/></button></div></div>{selectedPreview?<VideoPlayer video={selectedPreview} showOverlay={showOverlay} clusters={clusterMap} tracks={previewTracks} seekFrame={null} speed={speed} onSpeed={setSpeed}/>:<EmptyState icon="review" title="No processed video selected" body="Run the pipeline or choose an existing results video to inspect detections."/>}<div className="pipeline-preview-summary"><div><span>Detected tracks</span><strong>{previewStatus?.track_count||0}</strong></div><div><span>Assigned clusters</span><strong>{new Set(previewTracks.map(t=>t.cluster_id).filter(id=>id&&id!=='noise')).size}</strong></div><div><span>Unassigned tracks</span><strong>{previewTracks.filter(t=>t.cluster_id==='noise').length}</strong></div></div></section>
          <aside className="pipeline-results-column"><section className="surface pipeline-stats-card"><span className="eyebrow">Run summary</span><div className="pipeline-stat-grid"><Metric label="Videos processed" value={status?.videos_done||0}/><Metric label="Tracks generated" value={status?.tracks_found||0}/><Metric label="Embeddings" value={status?.embeddings_total||0}/><Metric label="Errors" value={status?.errors?.length||0} accent={status?.errors?.length?'warning':undefined}/></div>{status?.embedding_weights&&status.embedding_weights!=='finetuned'&&<div className="inline-alert"><Icon name="alert" size={16}/><span>{status.embedding_weights==='placeholder'?'No embedding model loaded; processing stopped safely.':'Pretrained BioCLIP weights were used instead of the fine-tuned checkpoint.'}</span></div>}</section><section className="surface processed-missions"><div className="pipeline-card-heading"><div><span className="eyebrow">Deployment output</span><h2>Processed missions</h2></div></div>{processedMissions.length?processedMissions.map(m=><div className="processed-mission-row" key={m.mission_id}><span><strong>{m.mission_id}</strong><small>{m.n_embeddings} track embeddings</small></span><Button variant="ghost" onClick={()=>onReviewResults(effectiveDeploymentId||currentDeployment,m.mission_id,null)}>Cluster Review</Button></div>):<p>No processed missions for this deployment.</p>}</section></aside>
        </div>
        {status?.queue?.length>0&&<section className="surface pipeline-queue-card"><div className="pipeline-card-heading"><div><span className="eyebrow">Per-video status</span><h2>Processing queue</h2></div><Badge tone="info">{status.queue.length} videos</Badge></div><div className="pipeline-queue-list">{status.queue.map((item,index)=><div key={item.name} className={item.status}><span>{item.status==='complete'?<Icon name="check" size={13}/>:item.status==='failed'?<Icon name="alert" size={13}/>:String(index+1).padStart(2,'0')}</span><strong className="mono">{item.name}</strong><Badge tone={item.status==='complete'?'success':item.status==='processing'?'info':item.status==='failed'?'error':'neutral'}>{pretty(item.status)}</Badge>{item.tracks!=null&&<small>{item.tracks} tracks</small>}</div>)}</div></section>}
        {status?.errors?.length>0&&<section className="surface pipeline-errors"><div className="pipeline-card-heading"><div><span className="eyebrow">Needs attention</span><h2>Processing errors</h2></div><Badge tone="error">{status.errors.length} errors</Badge></div>{status.errors.map((error,index)=><div key={`${error.video}-${index}`}><strong className="mono">{error.video}</strong><span>{error.error}</span></div>)}</section>}
        {runHistory.length>0&&<details className="surface pipeline-history"><summary><div><span className="eyebrow">Reproducibility</span><h2>Run history</h2></div><span>{runHistory.length} recent runs <Icon name="down" size={15}/></span></summary><div className="run-history-list">{runHistory.map((run,index)=><div key={`${run.started_at||index}`}><span><strong>{formatDate(run.started_at)}</strong><small>{run.finished_at?'Complete':'Interrupted'} · {run.videos?.length||0} videos</small></span><span><small>Device</small><strong>{run.machine?.device||'Unknown'}</strong></span><span><small>Threshold</small><strong>{run.settings?.conf_threshold??'Default'}</strong></span><span><small>Weights</small><strong>{run.embedding_weights||'Unknown'}</strong></span></div>)}</div></details>}
        <details className="surface pipeline-log" open={false}><summary><div><span className="eyebrow">Technical details</span><h2>Processing log</h2></div><span>{log.length} entries <Icon name="down" size={15}/></span></summary><div ref={logRef} className="pipeline-log-window">{log.length?log.map((line,index)=><div key={index} className={line.includes('FATAL')||line.includes('ERROR')?'error':line.includes('✓')?'success':line.includes('→')?'active':''}>{line}</div>):<span>No output yet. Run the pipeline to begin.</span>}</div></details>
      </div>
    </section>
    <RunConfirmation plan={confirmPlan} busy={startingPipeline} onClose={()=>setConfirmPlan(null)} onConfirm={startPipeline}/>
  </main>;
}

function VideoQueue({videos, selected, onSelect, missions, mission, onMission, state, collapsed, setCollapsed}) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState('needs');
  const [sort, setSort] = useState('order');
  const reviewed = videos.filter(v => v.status === 'approved').length;
  const clusterForVideo = useCallback(video => Object.values(state?.clusters || {}).filter(c => c.track_keys?.some(k => trackParts(k)[0] === video)), [state]);
  const filtered = useMemo(() => {
    let list = videos.filter(v => v.name.toLowerCase().includes(query.toLowerCase()));
    if (filter === 'needs') list = list.filter(v => v.status !== 'approved');
    if (filter === 'reviewed') list = list.filter(v => v.status === 'approved');
    if (filter === 'uncertain') list = list.filter(v => clusterForVideo(v.name).some(c => c.verification_status === 'uncertain' || (c.suggestion?.prob != null && c.suggestion.prob < .6)));
    if (sort === 'detections') list.sort((a,b) => b.track_count - a.track_count);
    if (sort === 'uncertainty') list.sort((a,b) => {
      const score = v => Math.min(...clusterForVideo(v.name).map(c => c.suggestion?.prob ?? 1), 1);
      return score(a) - score(b);
    });
    return list;
  }, [videos, query, filter, sort, clusterForVideo]);
  if (collapsed) return <aside className="video-queue collapsed"><button className="icon-button expand-queue" onClick={() => setCollapsed(false)} aria-label="Expand video queue"><Icon name="chevron"/></button><span>Videos</span></aside>;
  return <aside className="video-queue">
    <div className="panel-heading"><div><span className="eyebrow">Mission</span><select value={mission} onChange={e => onMission(e.target.value)}>{missions.map(m => <option key={m.mission_id} value={m.mission_id}>{m.mission_id}</option>)}</select></div><button className="icon-button" onClick={() => setCollapsed(true)} aria-label="Collapse video queue"><Icon name="close" size={15}/></button></div>
    <div className="queue-progress"><Progress value={videos.length ? reviewed/videos.length*100 : 0} label={`${reviewed} of ${videos.length} reviewed`}/></div>
    <label className="search-field"><Icon name="search" size={15}/><input value={query} onChange={e => setQuery(e.target.value)} placeholder="Search videos"/></label>
    <div className="filter-pills">{[['all','All'],['needs','Needs review'],['uncertain','Uncertain'],['reviewed','Reviewed']].map(([id,label]) => <button key={id} className={filter === id ? 'active' : ''} onClick={() => setFilter(id)}>{label}</button>)}</div>
    <div className="queue-sort"><span>{filtered.length} videos</span><select value={sort} onChange={e => setSort(e.target.value)}><option value="order">Processing order</option><option value="uncertainty">Most uncertain</option><option value="detections">Most detections</option></select></div>
    <div className="queue-list">{filtered.map((v, i) => <button key={v.name} className={selected === v.name ? 'selected' : ''} onClick={() => onSelect(v.name)}><span className={`status-mark ${v.status}`}>{v.status === 'approved' ? <Icon name="check" size={12}/> : String(i+1).padStart(2,'0')}</span><span><strong>{v.name}</strong><small>{v.track_count} detected tracks</small></span><Badge tone={v.status === 'approved' ? 'success' : v.status === 'processed' ? 'info' : 'neutral'}>{v.status === 'approved' ? 'Reviewed' : v.status === 'processed' ? 'Ready' : 'Queued'}</Badge></button>)}</div>
  </aside>;
}

function VideoPlayer({video, showOverlay, clusters, tracks, seekFrame, speed, onSpeed}) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [proxy, setProxy] = useState('loading');
  const [detectionData, setDetectionData] = useState(null);
  const requestRef = useRef(null);
  useEffect(() => {
    let alive = true;
    setProxy('loading'); setDetectionData(null);
    Promise.all([
      API.get(`/api/video/${encodeURIComponent(video)}/detections`),
      API.post(`/api/video/${encodeURIComponent(video)}/proxy/start`, {}),
    ]).then(([d]) => { if (alive) setDetectionData(d); }).catch(() => {});
    const poll = async () => {
      try { const res = await API.get(`/api/video/${encodeURIComponent(video)}/proxy-status`); if (!alive) return; setProxy(res.status); if (res.status !== 'ready' && res.status !== 'error') setTimeout(poll, 1200); }
      catch (_) { if (alive) setTimeout(poll, 1600); }
    }; poll();
    return () => { alive = false; };
  }, [video]);
  useEffect(() => { if (videoRef.current) videoRef.current.playbackRate = speed; }, [speed, proxy]);
  useEffect(() => {
    if (seekFrame == null || !videoRef.current || !detectionData) return;
    videoRef.current.currentTime = (detectionData.black_duration || 0) + seekFrame / (detectionData.fps || 30);
    videoRef.current.play().catch(() => {});
  }, [seekFrame, detectionData]);
  useEffect(() => {
    const draw = () => {
      const videoEl = videoRef.current, canvas = canvasRef.current;
      if (!videoEl || !canvas || !detectionData) { requestRef.current = requestAnimationFrame(draw); return; }
      const rect = videoEl.getBoundingClientRect();
      if (canvas.width !== Math.floor(rect.width) || canvas.height !== Math.floor(rect.height)) { canvas.width = Math.floor(rect.width); canvas.height = Math.floor(rect.height); }
      const ctx = canvas.getContext('2d'); ctx.clearRect(0,0,canvas.width,canvas.height);
      if (showOverlay && videoEl.readyState >= 2) {
        const frame = Math.max(0, Math.round((videoEl.currentTime - (detectionData.black_duration || 0)) * (detectionData.fps || 30)));
        const boxes = detectionData.detections?.[frame] || [];
        const byTrack = Object.fromEntries(tracks.map(t => [String(t.track_id), t.cluster_id]));
        boxes.forEach(box => {
          const cluster = clusters[byTrack[String(box.track_id)]];
          const color = cluster?.color || '#94A3B8';
          const x = box.x * canvas.width, y = box.y * canvas.height, w = box.w * canvas.width, h = box.h * canvas.height;
          ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.strokeRect(x,y,w,h);
          const label = `${cluster?.name || box.class || 'Detection'}  #${box.track_id}`;
          ctx.font = '500 11px Inter'; const tw = ctx.measureText(label).width + 12;
          ctx.fillStyle = color; ctx.fillRect(x, Math.max(0,y-22), tw, 22);
          ctx.fillStyle = '#07111d'; ctx.fillText(label, x+6, Math.max(14,y-7));
        });
      }
      requestRef.current = requestAnimationFrame(draw);
    };
    requestRef.current = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(requestRef.current);
  }, [detectionData, showOverlay, clusters, tracks]);
  useEffect(() => {
    const handler = e => {
      if (['INPUT','TEXTAREA','SELECT'].includes(document.activeElement?.tagName)) return;
      if (e.code === 'Space' && videoRef.current) { e.preventDefault(); videoRef.current.paused ? videoRef.current.play() : videoRef.current.pause(); }
    };
    window.addEventListener('keydown', handler); return () => window.removeEventListener('keydown', handler);
  }, []);
  return <div className="video-player">
    {proxy === 'ready' ? <><video ref={videoRef} src={`/api/video/${encodeURIComponent(video)}/proxy`} controls playsInline/><canvas ref={canvasRef}/></> : <div className="video-loading"><span className={proxy === 'error' ? 'error-orb' : 'loading-orb'}/><strong>{proxy === 'error' ? 'Video preview unavailable' : 'Preparing research proxy'}</strong><small>{proxy === 'error' ? 'Crop review and classification remain available.' : 'This happens once per video.'}</small></div>}
    <div className="player-top"><Badge tone="neutral">{video}</Badge><span className="overlay-state"><i className={showOverlay ? 'on' : ''}/>{showOverlay ? 'Detections visible' : 'Detections hidden'}</span></div>
    <label className="speed-control">Speed <select value={speed} onChange={e => onSpeed(+e.target.value)}><option value=".5">0.5×</option><option value="1">1×</option><option value="1.5">1.5×</option><option value="2">2×</option></select></label>
  </div>;
}

function ClusterStrip({clusters, tracks, selected, onSelect, onSeek, onTrackSelect, selectedTracks, onExpand}) {
  const current = clusters.filter(c => c.track_keys?.some(k => tracks.some(t => t.track_key === k)));
  return <section className="cluster-strip"><div className="strip-heading"><div><span className="eyebrow">Current video</span><h2>Detected clusters <Badge tone="neutral">{current.length}</Badge></h2></div><button className="text-button" onClick={onExpand}>Browse deployment clusters <Icon name="chevron" size={14}/></button></div>
    <div className="cluster-list">{current.map(cluster => {
      const clusterTracks = tracks.filter(t => t.cluster_id === cluster.id);
      const sample = clusterTracks.slice(0,3);
      const status = cluster.verification_status;
      return <article key={cluster.id} className={`cluster-row ${selected === cluster.id ? 'selected' : ''}`} onClick={() => onSelect(cluster.id)}>
        <div className="cluster-color" style={{background:cluster.color}}/>
        <div className="crop-stack">{sample.map((track, i) => <button key={track.track_key} className={selectedTracks.has(track.track_key) ? 'selected' : ''} onClick={e => {e.stopPropagation(); onTrackSelect(track.track_key); onSeek(track.first_frame);}} title={`Track ${track.track_id} · jump to footage`}><img src={cropUrl(track.track_key, {variant:['early','mid','late'][i]})}/><span>#{track.track_id}</span></button>)}</div>
        <div className="cluster-copy"><span className="cluster-id">{cluster.id.replace('cluster_','CL-')}</span><strong><i>{cluster.name}</i></strong><small>{clusterTracks.length} tracks in video · {cluster.track_keys?.length || 0} deployment-wide</small></div>
        <div className="cluster-prediction">{cluster.suggestion && !cluster.taxonomy && <><span>AI suggestion</span><strong><i>{cluster.suggestion.label}</i></strong></>}{cluster.taxonomy && <><span>Human identification</span><strong><i>{cluster.taxonomy.scientificName}</i></strong></>}</div>
        <Badge tone={status === 'verified' ? 'success' : status === 'uncertain' ? 'warning' : 'neutral'}>{status === 'verified' ? 'Verified' : status === 'uncertain' ? 'Uncertain' : 'Needs review'}</Badge>
        <button className="icon-button" onClick={e => {e.stopPropagation(); onSelect(cluster.id);}} aria-label="Cluster actions"><Icon name="more"/></button>
      </article>;
    })}</div>
    {!current.length && <EmptyState icon="review" title="No clusters in this video" body="This clip has no organism tracks available for review."/>}
  </section>;
}

function ClassificationPanel({cluster, tracks, selectedTracks, onConfirm, onReject, onUncertain, onMove, clusters, collapsed, setCollapsed}) {
  if (collapsed) return <aside className="classification-panel collapsed"><button className="icon-button" onClick={() => setCollapsed(false)} aria-label="Expand classification panel"><Icon name="chevron"/></button><span>Classification</span></aside>;
  if (!cluster) return <aside className="classification-panel"><div className="panel-heading"><div><span className="eyebrow">Classification</span><h2>No cluster selected</h2></div></div><EmptyState title="Select a cluster" body="Choose a cluster below the video to inspect its prediction and taxonomy."/></aside>;
  const representative = cluster.representative || cluster.track_keys?.[0];
  const suggestion = cluster.suggestion || {};
  const taxonomy = cluster.taxonomy || {};
  const name = taxonomy.scientificName || suggestion.label || cluster.name;
  const confidence = suggestion.prob;
  return <aside className="classification-panel">
    <div className="panel-heading"><div><span className="eyebrow">Classification</span><h2>{cluster.id.replace('cluster_','Cluster ')}</h2></div><button className="icon-button" onClick={() => setCollapsed(true)} aria-label="Collapse classification panel"><Icon name="close" size={15}/></button></div>
    <div className="classification-scroll">
      <div className="hero-crop">{representative ? <img src={cropUrl(representative)}/> : <span><Icon name="species" size={28}/></span>}<div><Badge tone={cluster.label_source?.startsWith('human') ? 'success' : 'info'}>{cluster.label_source?.startsWith('human') ? 'Human identified' : 'AI prediction'}</Badge></div></div>
      <div className="prediction-block"><span>{cluster.label_source?.startsWith('human') ? 'Current identification' : 'Model suggestion'}</span><h2><i>{name || 'No suggestion'}</i></h2><div className="prediction-meta"><span>{taxonomy.taxonRank || suggestion.level || 'Unranked'}</span>{confidence != null && <span>{Math.round(confidence*100)}% confidence</span>}</div></div>
      <dl className="classification-facts"><div><dt>Verification</dt><dd><Badge tone={cluster.verification_status === 'verified' ? 'success' : cluster.verification_status === 'uncertain' ? 'warning' : 'neutral'}>{pretty(cluster.verification_status || 'Not reviewed')}</Badge></dd></div><div><dt>Associated tracks</dt><dd>{cluster.track_keys?.length || 0} deployment-wide</dd></div><div><dt>Selected tracks</dt><dd>{selectedTracks.size || 'None'}</dd></div></dl>
      <details className="disclosure"><summary>Taxonomy <Icon name="down" size={14}/></summary><dl>{['family','genus','species'].map(k => <div key={k}><dt>{pretty(k)}</dt><dd><i>{taxonomy[k] || suggestion[k] || 'Not available'}</i></dd></div>)}</dl></details>
      {cluster.original_prediction && <details className="disclosure"><summary>Original model prediction <Icon name="down" size={14}/></summary><p><i>{cluster.original_prediction.label}</i> · {cluster.original_prediction.confidence != null ? `${Math.round(cluster.original_prediction.confidence*100)}%` : 'confidence not available'}</p></details>}
      <details className="disclosure"><summary>Cluster management <Icon name="down" size={14}/></summary><label className="field"><span>Move selected tracks</span><select defaultValue="" onChange={e => {if(e.target.value) onMove(e.target.value)}}><option value="">Choose destination…</option>{clusters.filter(c => c.id !== cluster.id).map(c => <option key={c.id} value={c.id}>{c.name}</option>)}</select></label><small className="hint">Select crops below the video, then choose a destination cluster.</small></details>
    </div>
    <div className="classification-actions"><Button variant="primary" onClick={onConfirm} disabled={!suggestion.label && !taxonomy.scientificName && AUTO_NAME.test(cluster.name || '')}>Confirm Label <kbd>A</kbd></Button><div><Button variant="secondary" onClick={onReject}>Reject Label <kbd>R</kbd></Button><Button variant="ghost" onClick={onUncertain}>Mark Uncertain <kbd>U</kbd></Button></div></div>
  </aside>;
}

function InitializeReview({videos, onInitialize, loading}) {
  const [seed, setSeed] = useState(() => videos.find(v => v.track_count)?.name || '');
  return <div className="initialize-review"><EmptyState icon="review" title="Prepare this mission for review" body="Choose a video with detections to initialize deployment-wide clustering." action={<div className="initialize-form"><label className="field"><span>Seed video</span><select value={seed} onChange={e => setSeed(e.target.value)}>{videos.filter(v => v.track_count).map(v => <option key={v.name} value={v.name}>{v.name} · {v.track_count} tracks</option>)}</select></label><Button variant="primary" disabled={!seed || loading} onClick={() => onInitialize({seed_video:seed, min_cluster_size:2, min_samples:1})}>{loading ? 'Initializing…' : 'Initialize review'}</Button></div>}/></div>;
}

function ClusterBrowser({open, onClose, clusters, onSelect}) {
  const [query, setQuery] = useState('');
  if (!open) return null;
  const visible = clusters.filter(c => `${c.name} ${c.id}`.toLowerCase().includes(query.toLowerCase()));
  return <div className="modal-backdrop" onMouseDown={e => e.target === e.currentTarget && onClose()}><div className="modal cluster-browser" role="dialog" aria-modal="true" aria-label="Deployment clusters"><div className="modal-header"><div><span className="eyebrow">Deployment-wide</span><h2>Cluster browser</h2></div><button className="icon-button" onClick={onClose}><Icon name="close"/></button></div><label className="search-field"><Icon name="search" size={15}/><input autoFocus value={query} onChange={e => setQuery(e.target.value)} placeholder="Search clusters"/></label><div className="browser-grid">{visible.map(c => <button key={c.id} onClick={() => {onSelect(c.id); onClose();}}><span className="browser-image">{c.representative ? <img src={cropUrl(c.representative)}/> : <Icon name="species"/>}</span><span><strong><i>{c.name}</i></strong><small>{c.track_keys?.length || 0} tracks · {c.verification_status === 'verified' ? 'Verified' : 'Needs review'}</small></span><i className="swatch" style={{background:c.color}}/></button>)}</div></div></div>;
}

function TatorExportModal({open, onClose, onToast}) {
  const [preview, setPreview] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState('');
  const loadPreview = useCallback(async () => {
    setLoading(true); setError('');
    try {
      const [plan, prior] = await Promise.all([API.post('/api/tator/preview',{}),API.get('/api/tator/history')]);
      setPreview(plan); setHistory(prior.exports||[]);
    } catch(e) { setPreview(null); setError(e.message); }
    finally { setLoading(false); }
  }, []);
  useEffect(() => { if (open) loadPreview(); }, [open, loadPreview]);
  if (!open) return null;
  const startExport = async () => {
    setExporting(true); setError('');
    try {
      await API.post('/api/tator/transfer',{});
      while (true) {
        await new Promise(resolve=>setTimeout(resolve,1000));
        const next = await API.get('/api/tator/status');
        if (next.status==='running') continue;
        if (next.status==='error') throw new Error(next.error||'Tator export failed.');
        const result = next.result||{};
        setHistory((await API.get('/api/tator/history')).exports||[]);
        onToast({title:result.already_present?'Tator is up to date':'Exported to Tator',text:result.already_present?'The matching immutable version already contains these annotations.':`${result.created_localizations||0} boxes and ${result.created_tracks||0} tracks were created.`});
        setPreview(p=>p?{...p,version:{...p.version,id:result.version_id,action:'reuse'}}:p);
        break;
      }
    } catch(e) { setError(e.message); }
    finally { setExporting(false); }
  };
  const testConnection = async () => {setLoading(true);setError('');try{await API.post('/api/tator/test',{});await loadPreview();}catch(e){setError(e.message);setLoading(false);}};
  return <div className="modal-backdrop"><div className="modal tator-export-modal" role="dialog" aria-modal="true" aria-label="Export annotations to Tator"><div className="modal-header"><div><span className="eyebrow">External annotation layer</span><h2>Export to Tator</h2></div><button type="button" className="icon-button" disabled={exporting} onClick={onClose}><Icon name="close"/></button></div>{loading?<div className="modal-loading"><span className="loading-orb"/><strong>Checking project, media, and annotation schema…</strong></div>:preview?<div className="tator-export-body"><section className="tator-destination"><div><span>Destination</span><strong>{preview.project_name}</strong><small>{preview.project_id} · {preview.media_count} of {preview.media_total} media matched</small></div><Badge dot tone={preview.ok?'success':'error'}>{preview.ok?'Ready':'Blocked'}</Badge></section><div className="tator-counts"><Metric label="Detections" value={preview.detection_count}/><Metric label="Tracks" value={preview.track_count}/><Metric label="Clusters" value={preview.cluster_count}/><Metric label="Species labels" value={preview.species_count}/></div><section><span className="eyebrow">Annotation mapping</span><div className="mapping-table">{preview.mapping.map(row=><div key={row.source}><strong>{row.source}</strong><Icon name="arrow" size={14}/><span><strong>{row.target}</strong><small>{row.detail}</small></span></div>)}</div></section><section className="tator-schema"><div><span>Localization type</span><strong>{preview.localization_type.name}</strong><Badge tone={preview.localization_type.action==='reuse'?'info':'warning'}>{preview.localization_type.action}</Badge></div><div><span>Track state type</span><strong>{preview.track_type.name}</strong><Badge tone={preview.track_type.action==='reuse'?'info':'warning'}>{preview.track_type.action}</Badge></div><div><span>Version</span><strong>{preview.version.name}</strong><Badge tone={preview.version.action==='reuse'?'info':'warning'}>{preview.version.action}</Badge></div></section>{preview.missing_media?.length>0&&<div className="inline-alert pipeline-error"><Icon name="alert" size={16}/><span>{preview.missing_media.length} processed videos do not have a unique Tator media match: {preview.missing_media.slice(0,5).join(', ')}{preview.missing_media.length>5?'…':''}</span></div>}<div className="preservation-note"><Icon name="history" size={17}/><span>Each output fingerprint uses an immutable Tator Version. Stable elemental IDs relate variants across versions; existing marks, edits, and deleted variants are preserved rather than patched.</span></div>{history.length>0&&<details className="tator-history"><summary>Previous exports ({history.length}) <Icon name="down" size={14}/></summary>{history.slice().reverse().slice(0,5).map((item,index)=><div key={`${item.finished_at}-${index}`}><span><strong>{formatDate(item.finished_at)}</strong><small>Version {item.version_id}</small></span><span>{item.created_localizations||0} boxes · {item.created_tracks||0} tracks</span></div>)}</details>}</div>:<div className="modal-loading error"><Icon name="alert" size={24}/><strong>Export preview unavailable</strong><p>{error||'Tator is not configured.'}</p></div>}{error&&preview&&<div className="inline-alert pipeline-error"><Icon name="alert" size={16}/><span>{error}</span></div>}<div className="modal-footer"><Button variant="secondary" onClick={testConnection} disabled={loading||exporting}>Test connection</Button><div><Button variant="ghost" onClick={onClose} disabled={exporting}>Close</Button><Button variant="primary" icon="upload" onClick={startExport} disabled={!preview?.ok||exporting||loading}>{exporting?'Exporting…':'Export annotations'}</Button></div></div></div></div>;
}

function ReviewPage({state, setState, videos, setVideos, mission, missions, onMission, onToast, onSpeciesRefresh}) {
  const [video, setVideo] = useState(() => {
    const target = localStorage.getItem('natgeo.targetVideo');
    if (target) localStorage.removeItem('natgeo.targetVideo');
    return (target && videos.some(v => v.name === target) ? target : null) || state?.current_video || videos.find(v => v.status !== 'approved')?.name || videos[0]?.name || '';
  });
  const [tracks, setTracks] = useState([]);
  const [selectedCluster, setSelectedCluster] = useState(null);
  const [selectedTracks, setSelectedTracks] = useState(new Set());
  const [queueCollapsed, setQueueCollapsed] = useState(false);
  const [classCollapsed, setClassCollapsed] = useState(false);
  const [showOverlay, setShowOverlay] = useState(() => localStorage.getItem('natgeo.overlay') !== 'false');
  const [speed, setSpeed] = useState(1);
  const [seekFrame, setSeekFrame] = useState(null);
  const [loading, setLoading] = useState(false);
  const [tatorOpen, setTatorOpen] = useState(false);
  const [correcting, setCorrecting] = useState(false);
  const [browser, setBrowser] = useState(false);
  const [leftWidth, setLeftWidth] = useState(260);
  const [rightWidth, setRightWidth] = useState(340);
  const clusters = Object.values(state?.clusters || {});
  const clusterMap = state?.clusters || {};
  const cluster = selectedCluster ? clusterMap[selectedCluster] : null;
  const loadTracks = useCallback(async name => {
    if (!name) return setTracks([]);
    try {
      const data = await API.get(`/api/video/${encodeURIComponent(name)}/tracks`); setTracks(data);
      const target = localStorage.getItem('natgeo.targetCluster');   // "Go to cluster" from the Training page
      if (target) { localStorage.removeItem('natgeo.targetCluster'); setSelectedCluster(target); return; }
      const first = data.find(t => t.cluster_id !== 'noise') || data[0]; if (first) setSelectedCluster(first.cluster_id);
    }
    catch (e) { onToast({error:e.message}); }
  }, []);
  useEffect(() => { loadTracks(video); }, [video, state]);
  useEffect(() => { localStorage.setItem('natgeo.overlay', showOverlay); }, [showOverlay]);
  const selectVideo = async name => {
    setVideo(name); setSelectedTracks(new Set());
    const item = videos.find(v => v.name === name);
    if (item?.status === 'pending') {
      setLoading(true);
      try { const next = await API.post('/api/process-video', {video_name:name, threshold:state?.cosine_threshold ?? .25}); setState(next); setVideos(await API.get('/api/videos')); }
      catch(e) { onToast({error:e.message}); } finally { setLoading(false); }
    }
  };
  const classify = async (action, payload = {}) => {
    if (!cluster) return;
    try {
      const result = await API.post('/api/classifications', {action, cluster_id:cluster.id, track_keys:[...selectedTracks], scope:selectedTracks.size ? 'selected_tracks' : 'cluster', ...payload});
      setState(result.state); setSelectedCluster(result.cluster_id); setSelectedTracks(new Set()); onSpeciesRefresh(result.species);
      const historyId = result._label_change?.history_id;
      onToast(action === 'uncertain'
        ? {title:'Marked uncertain', text:'Not used for training. This cluster is queued for future review.', historyId}
        : result.note ? {title:'Identification saved', text:result.note, historyId, warn:true}
        : {title:'Identification saved', text:'Verified in WoRMS: the model learns it in the next version.', historyId});
      setCorrecting(false);
    } catch(e) { onToast({error:e.message}); }
  };
  const moveTracks = async destination => {
    if (!selectedTracks.size) return onToast({error:'Select one or more crop tracks first.'});
    try { const next = await API.post('/api/reassign', {track_keys:[...selectedTracks], target_cluster_id:destination}); setState(next); setSelectedTracks(new Set()); onToast({text:'Selected tracks moved to the destination cluster.'}); }
    catch(e) { onToast({error:e.message}); }
  };
  const approveNext = async () => {
    if (!video) return;
    try { const next = await API.post('/api/approve', {video_name:video}); setState(next); const fresh = await API.get('/api/videos'); setVideos(fresh); if (next.current_video) selectVideo(next.current_video); onToast({title:'Video reviewed', text:'Progress saved. Moving to the next video.'}); }
    catch(e) { onToast({error:e.message}); }
  };
  const previous = () => { const i = videos.findIndex(v => v.name === video); if (i > 0) selectVideo(videos[i-1].name); };
  const next = () => { const i = videos.findIndex(v => v.name === video); if (i >= 0 && i < videos.length-1) selectVideo(videos[i+1].name); };
  useEffect(() => {
    const handler = e => {
      if (['INPUT','TEXTAREA','SELECT'].includes(document.activeElement?.tagName) || correcting) return;
      if (e.key.toLowerCase() === 'a') classify('confirm');
      if (e.key.toLowerCase() === 'r') setCorrecting(true);
      if (e.key.toLowerCase() === 'u') classify('uncertain');
      if (e.key === 'ArrowLeft') previous();
      if (e.key === 'ArrowRight') next();
    };
    window.addEventListener('keydown', handler); return () => window.removeEventListener('keydown', handler);
  });
  const startResize = (side, e) => {
    e.preventDefault(); const startX = e.clientX, start = side === 'left' ? leftWidth : rightWidth;
    const move = ev => side === 'left' ? setLeftWidth(clamp(start + ev.clientX-startX, 220, 390)) : setRightWidth(clamp(start - ev.clientX+startX, 300, 480));
    const up = () => { window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up); };
    window.addEventListener('pointermove', move); window.addEventListener('pointerup', up);
  };
  if (!state?.initialized) return <main className="review-layout init"><VideoQueue videos={videos} selected={video} onSelect={setVideo} missions={missions} mission={mission} onMission={onMission} state={state} collapsed={queueCollapsed} setCollapsed={setQueueCollapsed}/><InitializeReview videos={videos} loading={loading} onInitialize={async body => {setLoading(true); try {const next=await API.post('/api/initialize',body);setState(next);setVideo(body.seed_video);}catch(e){onToast({error:e.message});}finally{setLoading(false);}}}/></main>;
  return <main className="review-layout" style={{'--queue-width':queueCollapsed?'50px':`${leftWidth}px`,'--class-width':classCollapsed?'50px':`${rightWidth}px`}}>
    <VideoQueue videos={videos} selected={video} onSelect={selectVideo} missions={missions} mission={mission} onMission={onMission} state={state} collapsed={queueCollapsed} setCollapsed={setQueueCollapsed}/>
    {!queueCollapsed && <div className="resize-handle left" onPointerDown={e => startResize('left',e)}/>}
    <section className="review-center">
      <div className="review-toolbar"><div><span className="mono">{video || 'Select a video'}</span>{video && <Badge tone={videos.find(v=>v.name===video)?.status === 'approved' ? 'success' : 'info'}>{pretty(videos.find(v=>v.name===video)?.status)}</Badge>}</div><div><Button variant="secondary" icon="upload" onClick={()=>setTatorOpen(true)}>Export to Tator</Button><button className={`icon-button ${showOverlay?'active':''}`} onClick={() => setShowOverlay(!showOverlay)} title="Toggle detection overlays"><Icon name={showOverlay?'eye':'eyeOff'}/></button><Button variant="ghost" onClick={previous}>Previous</Button><Button variant="primary" onClick={approveNext} disabled={!video || loading}>Approve &amp; Next</Button></div></div>
      <div className="review-scroll">{video ? <><VideoPlayer video={video} showOverlay={showOverlay} clusters={clusterMap} tracks={tracks} seekFrame={seekFrame} speed={speed} onSpeed={setSpeed}/><ClusterStrip clusters={clusters} tracks={tracks} selected={selectedCluster} onSelect={setSelectedCluster} onSeek={frame => {setSeekFrame(null); requestAnimationFrame(()=>setSeekFrame(frame));}} onTrackSelect={key => setSelectedTracks(prev => {const next=new Set(prev);next.has(key)?next.delete(key):next.add(key);return next;})} selectedTracks={selectedTracks} onExpand={() => setBrowser(true)}/></> : <EmptyState icon="review" title="Select a video" body="Choose a video from the queue to begin reviewing footage."/>}</div>
    </section>
    {!classCollapsed && <div className="resize-handle right" onPointerDown={e => startResize('right',e)}/>}
    <ClassificationPanel cluster={cluster} tracks={tracks} selectedTracks={selectedTracks} onConfirm={() => classify('confirm')} onReject={() => setCorrecting(true)} onUncertain={() => classify('uncertain')} onMove={moveTracks} clusters={clusters} collapsed={classCollapsed} setCollapsed={setClassCollapsed}/>
    <ClusterBrowser open={browser} onClose={() => setBrowser(false)} clusters={clusters} onSelect={setSelectedCluster}/>
    {correcting && <TaxonomyModal title="Correct Identification" cluster={cluster} selectedTracks={selectedTracks} onClose={() => setCorrecting(false)} onSave={payload => classify('correct', payload)}/>}
    <TatorExportModal open={tatorOpen} onClose={()=>setTatorOpen(false)} onToast={onToast}/>
  </main>;
}

function TaxonomyModal({title = 'Add Species', cluster, selectedTracks = new Set(), onClose, onSave}) {
  const [query, setQuery] = useState('');
  const [results, setResults] = useState([]);
  const [selected, setSelected] = useState(null);
  const [searching, setSearching] = useState(false);
  const [apiState, setApiState] = useState('idle');
  const [manual, setManual] = useState(false);
  const [manualName, setManualName] = useState('');
  const [manualRank, setManualRank] = useState('Morphospecies');
  const [family, setFamily] = useState('');
  const [genus, setGenus] = useState('');
  const [species, setSpecies] = useState('');
  const [tentative, setTentative] = useState(false);
  const [scope, setScope] = useState(selectedTracks.size ? 'selected_tracks' : 'cluster');
  const [notes, setNotes] = useState('');
  const [saving, setSaving] = useState(false);
  const representative = cluster?.representative || cluster?.track_keys?.[0];
  useEffect(() => {
    if (query.trim().length < 2 || manual) { setResults([]); setApiState('idle'); return; }
    const controller = new AbortController();
    const id = setTimeout(async () => {
      setSearching(true);
      try {
        const data = await API.request(`/api/taxonomy/search?q=${encodeURIComponent(query.trim())}`, {signal:controller.signal});
        setResults(data.results || []); setApiState(data.source === 'unavailable' ? 'unavailable' : 'ready');
      } catch(e) { if (e.name !== 'AbortError') setApiState('unavailable'); }
      finally { setSearching(false); }
    }, 280);
    return () => {clearTimeout(id); controller.abort();};
  }, [query, manual]);
  const choose = async record => {
    setSelected(record); setResults([]); setQuery(record.scientificName);
    if (record.aphiaId && record.source !== 'library') {
      try { const detail = await API.get(`/api/taxonomy/${record.aphiaId}`); setSelected(detail.taxonomy); }
      catch (_) { /* search result remains usable during a detail outage */ }
    }
  };
  const submit = async () => {
    const taxonomy = manual ? {scientificName:manualName.trim(),taxonRank:manualRank,family:family.trim()||null,genus:genus.trim()||null,species:species.trim()||null,morphospecies:manualRank==='Morphospecies'?manualName.trim():null,aphiaId:null} : selected;
    if (!taxonomy?.scientificName) return;
    setSaving(true);
    try { await onSave({taxonomy, tentative:tentative || manual, scope:cluster ? scope : undefined, notes}); }
    finally { setSaving(false); }
  };
  return <div className="modal-backdrop" onMouseDown={e => e.target === e.currentTarget && onClose()}><div className="modal taxonomy-modal" role="dialog" aria-modal="true" aria-labelledby="taxonomy-title">
    <div className="modal-header"><div><span className="eyebrow">Human verification</span><h2 id="taxonomy-title">{title}</h2></div><button className="icon-button" onClick={onClose} aria-label="Close"><Icon name="close"/></button></div>
    {cluster && <div className="rejected-summary"><span className="modal-crop">{representative ? <img src={cropUrl(representative)}/> : <Icon name="species"/>}</span><div><span>Rejected prediction</span><strong><i>{cluster.suggestion?.label || cluster.name}</i></strong><small>{cluster.suggestion?.prob != null ? `${Math.round(cluster.suggestion.prob*100)}% model confidence` : 'Confidence not available'}</small></div></div>}
    {!manual ? <>
      <label className="field taxonomy-search"><span>Search for a taxon</span><div className="search-field large"><Icon name="search"/><input autoFocus value={query} onChange={e => {setQuery(e.target.value);setSelected(null);}} placeholder="Search by common name, family, genus, or species…"/>{searching && <i className="inline-spinner"/>}</div></label>
      {apiState === 'unavailable' && <div className="inline-alert"><Icon name="alert" size={16}/><span>WoRMS is temporarily unavailable. Your search is preserved; you can retry or enter the identification manually.</span></div>}
      {!!results.length && <div className="search-results">{results.map((r,i) => <button key={`${r.aphiaId||r.scientificName}-${i}`} onClick={() => choose(r)}><span><strong><i>{r.scientificName}</i></strong><small>{r.taxonRank || 'Unranked'}{r.family ? ` · ${r.family}` : ''}</small></span>{r.source === 'library' ? <Badge tone="info">In library</Badge> : <span className="source-label">WoRMS</span>}</button>)}</div>}
      {query.length >= 2 && !searching && !results.length && !selected && apiState === 'ready' && <p className="no-results">No matching taxa found. Try a broader name or use manual entry.</p>}
      <button className="manual-link" onClick={() => setManual(true)}>Can’t find your taxon? <u>Enter manually</u></button>
    </> : <div className="manual-fields"><button className="text-button" onClick={() => setManual(false)}>← Back to taxonomy search</button><div className="form-grid"><label className="field span-2"><span>Scientific name or morphospecies ID</span><input autoFocus value={manualName} onChange={e => setManualName(e.target.value)} placeholder="e.g. Pandalidae sp. A"/></label><label className="field"><span>Identification rank</span><select value={manualRank} onChange={e => setManualRank(e.target.value)}><option>Family</option><option>Genus</option><option>Species</option><option>Morphospecies</option></select></label><label className="field"><span>Family <small>optional</small></span><input value={family} onChange={e => setFamily(e.target.value)}/></label><label className="field"><span>Genus <small>optional</small></span><input value={genus} onChange={e => setGenus(e.target.value)}/></label><label className="field"><span>Species <small>optional</small></span><input value={species} onChange={e => setSpecies(e.target.value)}/></label></div><div className="inline-alert warning"><Icon name="alert" size={16}/><span>Manual taxa are saved as awaiting verification and excluded from training until verified.</span></div></div>}
    {(selected || (manual && manualName)) && <div className="taxonomy-preview"><div className="preview-heading"><span><Icon name="check" size={14}/></span><div><small>Selected identification</small><strong><i>{manual ? manualName : selected.scientificName}</i></strong></div><Badge tone={manual ? 'warning' : 'success'}>{manual ? 'Unverified' : 'WoRMS recognized'}</Badge></div><dl><div><dt>Rank</dt><dd>{manual ? manualRank : selected.taxonRank}</dd></div><div><dt>Family</dt><dd><i>{manual ? family || 'Not provided' : selected.family || 'Not available'}</i></dd></div><div><dt>Genus</dt><dd><i>{manual ? genus || 'Not provided' : selected.genus || 'Not available'}</i></dd></div><div><dt>Species</dt><dd><i>{manual ? species || 'Not provided' : selected.species || 'Not available'}</i></dd></div></dl><details><summary>View Full Taxonomy</summary><div className="full-taxonomy">{Object.entries(manual ? {} : selected).filter(([k,v]) => v && !['source','scientificName','taxonRank','family','genus','species'].includes(k)).map(([k,v]) => <span key={k}><small>{pretty(k)}</small><strong>{v}</strong></span>)}</div></details></div>}
    <div className="modal-options">{cluster && <label className="field"><span>Apply correction to</span><select value={scope} onChange={e => setScope(e.target.value)}><option value="cluster">Entire cluster ({cluster.track_keys?.length || 0} tracks)</option><option value="selected_tracks" disabled={!selectedTracks.size}>Selected track(s) ({selectedTracks.size})</option></select></label>}<label className="checkbox"><input type="checkbox" checked={tentative} onChange={e => setTentative(e.target.checked)}/><span><strong>Tentative identification</strong><small>Keep out of model training until verified</small></span></label><details className="notes"><summary>Add research notes <small>optional</small></summary><textarea value={notes} onChange={e => setNotes(e.target.value)} placeholder="Diagnostic features, uncertainty, or field notes…"/></details></div>
    <div className="modal-footer"><span className="workflow-hint">Search → Select → Save</span><div><Button variant="ghost" onClick={onClose}>Cancel</Button><Button variant="primary" onClick={submit} disabled={saving || !(selected?.scientificName || (manual && manualName.trim()))}>{saving ? 'Saving…' : 'Save Identification'}</Button></div></div>
  </div></div>;
}

function SpeciesCard({record, onClick}) {
  const t = record.taxonomy || {};
  return <button className="species-card" onClick={onClick}><div className="species-image">{record.representative ? <img src={cropUrl(record.representative,{deployment:record.representativeDeployment,mission:record.representativeMission})}/> : <span><Icon name="species" size={28}/></span>}<Badge tone={record.verificationStatus === 'verified' ? 'success' : 'warning'}>{record.verificationStatus === 'verified' ? 'Verified' : 'Awaiting verification'}</Badge></div><div className="species-copy"><span>{t.taxonRank || 'Unranked'}</span><h3><i>{record.name}</i></h3><p>{t.family || t.genus || 'Higher taxonomy not available'}</p><div><span>{record.trackCount} tracks</span><Badge tone={record.trainingStatus === 'Included in training' ? 'info' : 'neutral'}>{record.trainingStatus}</Badge></div></div></button>;
}

function TaxonDetail({record, onClose, onReview, onTraining}) {
  if (!record) return null;
  const t = record.taxonomy || {};
  return <div className="detail-drawer"><div className="drawer-header"><div><span className="eyebrow">Taxon record</span><h2><i>{record.name}</i></h2></div><button className="icon-button" onClick={onClose}><Icon name="close"/></button></div><div className="drawer-scroll"><div className="detail-hero">{record.representative ? <img src={cropUrl(record.representative,{deployment:record.representativeDeployment,mission:record.representativeMission})}/> : <span><Icon name="species" size={40}/></span>}</div><div className="detail-badges"><Badge tone={record.verificationStatus==='verified'?'success':'warning'}>{pretty(record.verificationStatus)}</Badge><Badge tone="info">{record.trainingStatus}</Badge></div><section><h3>Taxonomic hierarchy</h3><dl className="detail-list">{['phylum','class','subclass','order','suborder','family','subfamily','genus','species','subspecies','morphospecies'].map(k => t[k] && <div key={k}><dt>{pretty(k)}</dt><dd><i>{t[k]}</i></dd></div>)}</dl>{t.aphiaId && <a className="external-link" href={`https://www.marinespecies.org/aphia.php?p=taxdetails&id=${t.aphiaId}`} target="_blank" rel="noreferrer">WoRMS AphiaID {t.aphiaId} ↗</a>}</section><section><h3>Research record</h3><dl className="detail-list"><div><dt>Confirmed/associated tracks</dt><dd>{record.trackCount}</dd></div><div><dt>Training examples</dt><dd>{record.trainingExamples}</dd></div><div><dt>Deployments</dt><dd>{record.deployments.join(', ') || 'None'}</dd></div><div><dt>Last updated</dt><dd>{formatDate(record.lastUpdated)}</dd></div></dl></section><section><h3>Labels in clusters</h3>{(() => {
    const byCluster = {};
    record.observations.forEach(o => { const k = `${o.deployment}/${o.mission}/${o.clusterId}`; byCluster[k] = byCluster[k] || {...o, n: 0}; byCluster[k].n++; });
    const rows = Object.values(byCluster);
    return <>{rows.length ? <div className="cluster-label-list">{rows.slice(0, 12).map(o => <div key={`${o.mission}/${o.clusterId}`}><span><strong>{o.clusterId}</strong><small>{o.mission} · {o.n} tracks</small></span></div>)}</div> : <p className="muted">Not linked to any cluster.</p>}
      {onTraining && <button className="text-button" onClick={() => onTraining(record.name)}>Manage these labels in Training <Icon name="arrow" size={14}/></button>}</>;
  })()}</section><section><h3>Observations</h3><div className="observation-list">{record.observations.slice(0,20).map((o,i) => <button key={`${o.video}-${o.trackId}-${i}`} onClick={() => onReview(o)}><span><strong>{o.video}</strong><small>Track {o.trackId} · {o.mission}</small></span><Icon name="arrow" size={15}/></button>)}</div>{!record.observations.length && <p className="muted">This taxon was added independently of footage.</p>}</section></div></div>;
}

function SpeciesPage({species, setSpecies, onToast, openId, setOpenId, onReview, onTraining}) {
  const [query, setQuery] = useState('');
  const [rank, setRank] = useState('all');
  const [verification, setVerification] = useState('all');
  const [training, setTraining] = useState('all');
  const [view, setView] = useState('grid');
  const [adding, setAdding] = useState(false);
  const ranks = [...new Set(species.map(s => s.taxonomy?.taxonRank).filter(Boolean))].sort();
  const filtered = species.filter(s => {
    const t = s.taxonomy || {};
    const matches = `${s.name} ${t.family||''} ${t.genus||''} ${t.species||''} ${s.deployments.join(' ')}`.toLowerCase().includes(query.toLowerCase());
    return matches && (rank==='all'||t.taxonRank===rank) && (verification==='all'||s.verificationStatus===verification) && (training==='all'||s.trainingStatus===training);
  });
  const selected = species.find(s => s.id === openId);
  const saveStandalone = async payload => {
    try { const result = await API.post('/api/species', payload); setSpecies(result.species); setAdding(false); onToast({title:'Taxon added', text:'The record is now available in the Species library.'}); }
    catch(e) { onToast({error:e.message}); }
  };
  return <main className="page species-page"><div className="page-intro"><div><span className="eyebrow">Scientific taxonomy library</span><h1>Species</h1><p>An expanding record of identified marine taxa and their evidence.</p></div><div className="page-actions"><div className="export-menu"><Button variant="secondary" icon="export">Export</Button><div><a href="/api/species/export.csv">CSV</a><a href="/api/species/export.json">JSON</a></div></div><Button variant="primary" icon="plus" onClick={() => setAdding(true)}>Add Species</Button></div></div>
    <div className="library-metrics"><Metric label="Taxa in library" value={species.length}/><Metric label="Human verified" value={species.filter(s=>s.verificationStatus==='verified').length} accent="success"/><Metric label="Awaiting verification" value={species.filter(s=>s.verificationStatus!=='verified').length} accent="warning"/><Metric label="Included in model" value={species.filter(s=>s.trainingStatus==='Included in training').length}/></div>
    <section className="surface library"><div className="library-toolbar"><label className="search-field"><Icon name="search" size={16}/><input value={query} onChange={e=>setQuery(e.target.value)} placeholder="Search scientific name, family, genus, deployment…"/></label><select value={rank} onChange={e=>setRank(e.target.value)}><option value="all">All ranks</option>{ranks.map(r=><option key={r}>{r}</option>)}</select><select value={verification} onChange={e=>setVerification(e.target.value)}><option value="all">All verification</option><option value="verified">Verified</option><option value="awaiting_verification">Awaiting verification</option></select><select value={training} onChange={e=>setTraining(e.target.value)}><option value="all">All training states</option>{[...new Set(species.map(s=>s.trainingStatus))].map(t=><option key={t}>{t}</option>)}</select><div className="view-toggle"><button className={view==='grid'?'active':''} onClick={()=>setView('grid')}><Icon name="grid" size={16}/></button><button className={view==='table'?'active':''} onClick={()=>setView('table')}><Icon name="list" size={16}/></button></div></div>
      <div className="library-count"><span>{filtered.length} taxonomic records</span><small>Track counts are observations, not unique population estimates.</small></div>
      {view==='grid' ? <div className="species-grid">{filtered.map(s=><SpeciesCard key={s.id} record={s} onClick={()=>setOpenId(s.id)}/>)}</div> : <div className="species-table"><div className="table-head"><span>Taxon</span><span>Rank</span><span>Family</span><span>Tracks</span><span>Verification</span><span>Training</span></div>{filtered.map(s=><button key={s.id} onClick={()=>setOpenId(s.id)}><span><i>{s.name}</i></span><span>{s.taxonomy?.taxonRank||'—'}</span><span><i>{s.taxonomy?.family||'—'}</i></span><span>{s.trackCount}</span><span><Badge tone={s.verificationStatus==='verified'?'success':'warning'}>{pretty(s.verificationStatus)}</Badge></span><span>{s.trainingStatus}</span></button>)}</div>}
      {!filtered.length && <EmptyState title="No taxa match these filters" body="Clear one or more filters, or add a new taxonomic record."/>}
    </section>
    {adding && <TaxonomyModal onClose={()=>setAdding(false)} onSave={saveStandalone}/>}<TaxonDetail record={selected} onClose={()=>setOpenId(null)} onReview={onReview} onTraining={onTraining}/>
  </main>;
}

// ── Training: every label, every change and every model version in one place ──
// Changes are grouped under the model version that learned them; anything can be undone,
// and the next version is trained without it (each version is trained on the current labels).

const LABEL_STATUS = {
  confirmed: row => row.in_model ? ['success', 'In model'] : ['info', 'Next version'],
  checking: () => ['info', 'Looking up in WoRMS'],
  awaiting: () => ['warning', 'Awaiting verification'],
  uncertain: () => ['warning', 'Uncertain'],
  not_taxon: () => ['neutral', 'Not in WoRMS'],
  excluded: () => ['error', 'Removed from training'],
};
const STATUS_HELP = {
  awaiting: 'Not verified in WoRMS, so not used for training. Edit it and pick the taxon from the search.',
  uncertain: 'Marked uncertain, so not used for training.',
  not_taxon: "This name isn't a genus or family in WoRMS, so it doesn't teach the model.",
  excluded: 'Removed from training by a reviewer. The name is kept.',
};

function TimelineItem({item, onUndo}) {
  return <div className={`tl-item ${item.undone ? 'undone' : ''}`}>
    <span className="tl-dot"/>
    <div><p>{item.text}</p><small>{[item.mission, formatDateTime(item.at), item.note].filter(Boolean).join(' · ')}</small></div>
    {item.undoable ? <Button variant="ghost" onClick={() => onUndo(item.id)}>Undo</Button> : item.undone ? <Badge>Undone</Badge> : <span/>}
  </div>;
}

function LabelRow({row, onEdit, onExclude, onGoTo}) {
  const [open, setOpen] = useState(false);
  const [tone, text] = (LABEL_STATUS[row.status] || LABEL_STATUS.not_taxon)(row);
  const thumbs = row.examples.length ? row.examples : (row.representative ? [row.representative] : []);
  const params = {deployment: row.deployment, mission: row.mission};
  const taxon = row.taxon ? (row.taxon.genus ? `${row.taxon.genus} · ${row.taxon.family}` : `${row.taxon.family} (family)`) : '';
  return <div className="label-row">
    <div className="label-main">
      <button className="icon-button" onClick={() => setOpen(!open)} aria-label="Show training crops" style={{transform: open ? 'rotate(90deg)' : 'none'}}><Icon name="chevron" size={15}/></button>
      <span className="label-thumb">{thumbs[0] ? <img src={cropUrl(thumbs[0], params)}/> : <Icon name="species" size={18}/>}</span>
      <span className="label-name"><strong><i>{row.name}</i></strong><small>{taxon || row.cluster_id}</small></span>
      <span className="label-meta">{row.mission}<small>{row.cluster_id}</small></span>
      <span className="label-meta">{row.n_tracks} track{row.n_tracks === 1 ? '' : 's'}<small>{row.examples.length && (row.status === 'confirmed' || row.status === 'checking') ? `${row.examples.length} used as examples` : ''}</small></span>
      <span title={STATUS_HELP[row.status] || ''}><Badge tone={tone}>{text}</Badge></span>
      <span className="label-meta">{formatDateTime(row.named_at) || '—'}<small>{row.via === 'accept' ? 'Confirmed' : row.via ? 'Typed / corrected' : ''}</small></span>
      <span className="label-actions">
        <Button variant="ghost" onClick={() => onEdit(row)}>Edit</Button>
        {row.status === 'excluded' ? <Button variant="ghost" onClick={() => onExclude(row, false)}>Include again</Button>
          : (row.status === 'confirmed' || row.status === 'checking') && <Button variant="ghost" onClick={() => onExclude(row, true)}>Remove from training</Button>}
        <Button variant="ghost" onClick={() => onGoTo(row)}>Go to cluster</Button>
      </span>
    </div>
    {open && <div className="label-crops">{thumbs.map(k => <img key={k} src={cropUrl(k, params)} title={k}/>)}{STATUS_HELP[row.status] && <p className="muted">{STATUS_HELP[row.status]}</p>}</div>}
  </div>;
}

function TrainingPage({classifier, reloadKey, query, setQuery, onToast, onUndo, onGoTo, onChanged}) {
  const [tab, setTab] = useState('timeline');
  const [timeline, setTimeline] = useState(null);
  const [labels, setLabels] = useState([]);
  const [mission, setMission] = useState('all');
  const [status, setStatus] = useState('all');
  const [editing, setEditing] = useState(null);
  const load = useCallback(async () => {
    const [t, l] = await Promise.all([API.get('/api/training/timeline'), API.get('/api/labels')]);
    setTimeline(t); setLabels(l.labels || []);
  }, []);
  useEffect(() => { load().catch(e => onToast({error: e.message})); }, [load, reloadKey, classifier?.version, classifier?.state]);
  useEffect(() => { if (query) setTab('labels'); }, [query]);

  const after = async () => { onChanged(); await load(); };
  const undo = async id => { await onUndo(id); await load(); };
  const revert = async group => {
    if (!window.confirm(`Undo every change that went into model v${group.version}? Changes edited again since are skipped. A new version is then trained without them.`)) return;
    try {
      const r = await API.post('/api/training/revert', {version_event_id: group.id});
      onToast({title: `Reverted v${group.version}`, text: `${r.reverted.length} change(s) undone${r.skipped.length ? `, ${r.skipped.length} skipped: ${r.skipped.map(x => x.reason).join('; ')}` : ''}. Retraining now.`});
      await after();
    } catch (e) { onToast({error: e.message}); }
  };
  const label = async (url, body, row) => {
    try {
      const r = await API.post(url, {deployment: row.deployment, mission: row.mission, cluster_id: row.cluster_id, ...body});
      const historyId = r._label_change?.history_id;
      onToast(r.note ? {title: 'Saved', text: r.note, historyId, warn: true} : {title: 'Saved', text: 'The next model version reflects this change.', historyId});
      setEditing(null); await after();
    } catch (e) { onToast({error: e.message}); }
  };

  if (!timeline) return <main className="page"><div className="app-loading"><strong>Loading training history</strong><i/></div></main>;
  const busy = classifier?.state === 'pending' || classifier?.state === 'training';
  const missions = [...new Set(labels.map(r => r.mission))].sort();
  const q = (query || '').toLowerCase();
  const shown = labels.filter(r => (mission === 'all' || r.mission === mission) && (status === 'all' || r.status === status)
    && (!q || [r.name, r.taxon?.genus, r.taxon?.family, r.mission, r.cluster_id].some(x => (x || '').toLowerCase().includes(q))));
  const teaching = labels.filter(r => r.status === 'confirmed' || r.status === 'checking').length;

  return <main className="page training-page">
    <div className="page-intro"><div><span className="eyebrow">Model training</span><h1>Training</h1><p>Every label reviewers have confirmed, every change and every model version. Undo anything: the next version is trained without it.</p></div>
      <div className="page-actions segmented">{[['timeline', 'Timeline'], ['labels', 'All labels']].map(([id, name]) => <button key={id} className={tab === id ? 'active' : ''} onClick={() => setTab(id)}>{name}</button>)}</div></div>
    <div className="library-metrics">
      <Metric label="Current model" value={`v${timeline.current}`} detail={busy ? 'Retraining…' : (timeline.current === 1 ? 'Original model' : 'Up to date')}/>
      <Metric label="Labels teaching the model" value={teaching} accent="success"/>
      <Metric label="Waiting for next version" value={timeline.pending.filter(i => i.undoable).length}/>
      <Metric label="Not used for training" value={labels.length - teaching} accent="warning"/>
    </div>
    {tab === 'timeline' ? <section className="surface timeline">
      {(timeline.pending.length > 0 || busy) && <div className="tl-group pending">
        <div className="tl-head"><Badge tone="info" dot>Next version</Badge><strong>{busy ? 'Retraining…' : 'Waiting for the next retrain'}</strong><span>Undo here and the change never reaches the model.</span></div>
        {timeline.pending.map(i => <TimelineItem key={i.id} item={i} onUndo={undo}/>)}
      </div>}
      {timeline.versions.map(g => <div key={g.id} className="tl-group">
        <div className="tl-head"><strong>v{g.version}</strong>{g.version === timeline.current && <Badge tone="success">Current</Badge>}
          <span>{formatDateTime(g.at)} · {g.version === 1 ? 'back to the original model' : `trained on ${g.n_labels} label${g.n_labels === 1 ? '' : 's'}`}</span>
          {g.new_classes?.length > 0 && <Badge tone="info">new: {g.new_classes.join(', ')}</Badge>}
          {g.revertable && g.version > 1 && <Button variant="ghost" className="tl-revert" onClick={() => revert(g)}>Revert v{g.version}</Button>}</div>
        {g.items.length ? g.items.map(i => <TimelineItem key={i.id} item={i} onUndo={undo}/>) : <p className="muted tl-empty">No new label changes: retrained on names picked up when the app started, or after an undo.</p>}
      </div>)}
      <div className="tl-group original"><div className="tl-head"><strong>v1</strong>{timeline.current === 1 && <Badge tone="success">Current</Badge>}<span>{timeline.original.summary}</span></div></div>
    </section> : <section className="surface library">
      <div className="library-toolbar training-toolbar"><label className="search-field"><Icon name="search" size={16}/><input value={query || ''} onChange={e => setQuery(e.target.value)} placeholder="Search name, genus, family, mission, cluster…"/></label>
        <select value={mission} onChange={e => setMission(e.target.value)}><option value="all">All missions</option>{missions.map(m => <option key={m}>{m}</option>)}</select>
        <select value={status} onChange={e => setStatus(e.target.value)}><option value="all">All statuses</option>{Object.keys(LABEL_STATUS).map(k => <option key={k} value={k}>{k === 'confirmed' ? 'Teaching the model' : LABEL_STATUS[k]({})[1]}</option>)}</select></div>
      <div className="library-count"><span>{shown.length} labeled clusters</span><small>Click ▸ to see the crops the model learns from.</small></div>
      <div className="label-list">{shown.map(r => <LabelRow key={`${r.deployment}/${r.mission}/${r.cluster_id}`} row={r} onEdit={setEditing}
        onExclude={(row, excluded) => label('/api/labels/exclude', {excluded}, row)} onGoTo={onGoTo}/>)}</div>
      {!shown.length && <EmptyState icon="history" title="No labels match" body="Confirm or correct a cluster in Review and it appears here."/>}
    </section>}
    {editing && <TaxonomyModal title={`Edit label: ${editing.name}`} cluster={{name: editing.name, track_keys: [], suggestion: null}}
      onClose={() => setEditing(null)} onSave={payload => label('/api/classifications', {action: 'correct', ...payload, scope: 'cluster'}, editing)}/>}
  </main>;
}

function HelpDialog({open, onClose}) {
  if (!open) return null;
  const shortcuts = [['A','Confirm label'],['R','Reject label'],['U','Mark uncertain'],['Space','Play or pause footage'],['← / →','Previous or next video']];
  return <div className="modal-backdrop" onMouseDown={e=>e.target===e.currentTarget&&onClose()}><div className="modal small-modal"><div className="modal-header"><div><span className="eyebrow">Cluster review productivity</span><h2>Keyboard shortcuts</h2></div><button className="icon-button" onClick={onClose}><Icon name="close"/></button></div><div className="shortcut-list">{shortcuts.map(([key,label])=><div key={key}><kbd>{key}</kbd><span>{label}</span></div>)}</div><p className="hint">Shortcuts are disabled while typing in a field.</p></div></div>;
}

function SettingsDialog({open, onClose, onReset, onRetrain}) {
  if (!open) return null;
  return <div className="modal-backdrop" onMouseDown={e=>e.target===e.currentTarget&&onClose()}><div className="modal small-modal"><div className="modal-header"><div><span className="eyebrow">Advanced</span><h2>Workspace settings</h2></div><button className="icon-button" onClick={onClose}><Icon name="close"/></button></div><div className="settings-list"><div><span><strong>Retrain classifier</strong><small>Use accumulated verified feedback in the next model version.</small></span><Button variant="secondary" onClick={onRetrain}>Retrain</Button></div><div><span><strong>Restart clustering</strong><small>Clears the current mission’s clustering state. Existing exports are not changed.</small></span><Button variant="danger" onClick={onReset}>Restart</Button></div></div></div></div>;
}

function App() {
  const [view, setView] = useState(() => localStorage.getItem('natgeo.view') || 'home');
  const [state, setState] = useState(null);
  const [videos, setVideos] = useState([]);
  const [deployments, setDeployments] = useState([]);
  const [deployment, setDeployment] = useState('');
  const [missions, setMissions] = useState([]);
  const [mission, setMission] = useState('');
  const [species, setSpecies] = useState([]);
  const [classifier, setClassifier] = useState(null);
  const [versions, setVersions] = useState(null);
  const [pipeline, setPipeline] = useState(null);
  const [connections, setConnections] = useState(null);
  const [toast, setToast] = useState(null);
  const [settings, setSettings] = useState(false);
  const [help, setHelp] = useState(false);
  const [speciesOpenId, setSpeciesOpenId] = useState(null);
  const [trainingQuery, setTrainingQuery] = useState('');
  const [trainingReload, setTrainingReload] = useState(0);
  const [loading, setLoading] = useState(true);
  const [fatal, setFatal] = useState('');

  useEffect(() => { localStorage.setItem('natgeo.view', view); }, [view]);
  const refreshCore = useCallback(async () => {
    const [nextState, nextVideos, nextDeps, nextMissions, nextSpecies, nextClassifier, nextVersions, nextPipeline, nextConnections] = await Promise.all([
      API.get('/api/state'), API.get('/api/videos'), API.get('/api/deployments'), API.get('/api/review/missions'),
      API.get('/api/species'), API.get('/api/classifier/status'), API.get('/api/classifier/versions'), API.get('/api/pipeline/status'), API.get('/api/connections/status'),
    ]);
    setState(nextState); setVideos(nextVideos); setDeployments(nextDeps); setMissions(nextMissions);
    setSpecies(nextSpecies.species || []); setClassifier(nextClassifier); setVersions(nextVersions); setPipeline(nextPipeline);
    setConnections(nextConnections);
    setDeployment(nextDeps.find(d=>d.is_current)?.deployment_id || nextDeps[0]?.deployment_id || '');
    setMission(nextMissions.find(m=>m.is_current)?.mission_id || nextMissions[0]?.mission_id || '');
  }, []);
  useEffect(() => { refreshCore().catch(e => setFatal(e.message)).finally(()=>setLoading(false)); }, []);
  useEffect(() => {
    const id = setInterval(async () => {try {const [p,c]=await Promise.all([API.get('/api/pipeline/status'),API.get('/api/classifier/status')]);setPipeline(p);setClassifier(c);}catch(_){}}, 3500);
    return () => clearInterval(id);
  }, []);
  const switchDeployment = async id => {
    if (!id || id===deployment) return;
    try { const result=await API.post('/api/select-deployment',{deployment_id:id}); setDeployment(id); setMission(result.mission_id||''); await refreshCore(); }
    catch(e){setToast({error:e.message});}
  };
  const switchMission = async id => {
    if (!id || id===mission) return;
    try {await API.post('/api/select-review-mission',{mission_id:id});setMission(id);const [s,v,sp]=await Promise.all([API.get('/api/state'),API.get('/api/videos'),API.get('/api/species')]);setState(s);setVideos(v);setSpecies(sp.species||[]);}catch(e){setToast({error:e.message});}
  };
  const retrain = async () => {try{const result=await API.post('/api/classifier/retrain',{});setClassifier(result);setSettings(false);setToast({title:'Training queued',text:result.message||'Verified feedback will be evaluated in the next model version.'});}catch(e){setToast({error:e.message});}};
  const reset = async () => {if(!window.confirm('Restart clustering for this mission? This action cannot be undone.'))return;try{const next=await API.post('/api/reset',{});setState(next);setSettings(false);setToast({title:'Clustering restarted',text:'The mission is ready to initialize again.'});}catch(e){setToast({error:e.message});}};
  const openSpecies = id => {setSpeciesOpenId(id||null);setView('species');};
  const openTraining = query => {setTrainingQuery(typeof query === 'string' ? query : '');setSpeciesOpenId(null);setView('training');};
  const undo = async historyId => {
    try { const r = await API.post('/api/labels/undo', {history_id: historyId}); setToast({title: 'Undone', text: 'The next model version is trained without that change.'}); if (r.open_mission_changed) await refreshCore(); else setSpecies((await API.get('/api/species')).species || []); }
    catch (e) { setToast({error: e.message}); }
    setTrainingReload(n => n + 1);
  };
  const goToCluster = async row => {
    try {
      if (row.deployment !== deployment) await API.post('/api/select-deployment', {deployment_id: row.deployment});
      await API.post('/api/select-review-mission', {mission_id: row.mission});
      const key = row.representative || row.examples?.[0];
      if (key) localStorage.setItem('natgeo.targetVideo', trackParts(key)[0]);
      localStorage.setItem('natgeo.targetCluster', row.cluster_id);
      await refreshCore(); setView('review');
    } catch (e) { setToast({error: e.message}); }
  };
  const reviewPipelineResults = async (deploymentId, missionId, videoName) => {try{if(deploymentId&&deploymentId!==deployment)await API.post('/api/select-deployment',{deployment_id:deploymentId});if(missionId)await API.post('/api/select-review-mission',{mission_id:missionId});if(videoName)localStorage.setItem('natgeo.targetVideo',videoName);await refreshCore();setView('review');}catch(e){setToast({error:e.message});}};
  const reviewObservation = async observation => {try{if(observation.deployment!==deployment)await API.post('/api/select-deployment',{deployment_id:observation.deployment});await API.post('/api/select-review-mission',{mission_id:observation.mission});localStorage.setItem('natgeo.targetVideo',observation.video);setSpeciesOpenId(null);await refreshCore();setView('review');}catch(e){setToast({error:e.message});}};
  if (loading) return <div className="app-loading"><span className="natgeo-mark"/><strong>Loading research workspace</strong><i/></div>;
  if (fatal) return <div className="app-error"><Icon name="alert" size={28}/><h1>Workspace unavailable</h1><p>{fatal}</p><Button variant="primary" onClick={()=>location.reload()}>Try again</Button></div>;
  return <div className="app-shell">
<<<<<<< HEAD
    <TopNav view={view} setView={setView} deployments={deployments} currentDeployment={deployment} onDeploymentChange={switchDeployment} openSettings={()=>setSettings(true)} openHelp={()=>setHelp(true)}/>
    {view==='home' && <HomePage state={state} videos={videos} species={species} classifier={classifier} versions={versions} pipeline={pipeline} mission={mission} onContinue={()=>setView('review')} onImport={()=>setImportOpen(true)} onSpecies={openSpecies} onRetrain={retrain} onTraining={openTraining}/>}
    {view==='pipeline' && <PipelinePage deployments={deployments} currentDeployment={deployment} currentMission={mission} videos={videos} state={state} pipeline={pipeline} setPipeline={setPipeline} onRefresh={refreshCore} onReviewResults={reviewPipelineResults} onToast={setToast}/>}
    {view==='review' && <ReviewPage key={`${deployment}-${mission}`} state={state} setState={setState} videos={videos} setVideos={setVideos} mission={mission} missions={missions} onMission={switchMission} onToast={setToast} onSpeciesRefresh={setSpecies}/>}
    {view==='species' && <SpeciesPage species={species} setSpecies={setSpecies} onToast={setToast} openId={speciesOpenId} setOpenId={setSpeciesOpenId} onReview={reviewObservation} onTraining={openTraining}/>}
    {view==='training' && <TrainingPage classifier={classifier} reloadKey={trainingReload} query={trainingQuery} setQuery={setTrainingQuery} onToast={setToast} onUndo={undo} onGoTo={goToCluster} onChanged={() => refreshCore().catch(() => {})}/>}
    <Toast toast={toast} onClose={()=>setToast(null)} onUndo={async id => {setToast(null); await undo(id);}}/><HelpDialog open={help} onClose={()=>setHelp(false)}/><SettingsDialog open={settings} onClose={()=>setSettings(false)} onReset={reset} onRetrain={retrain}/><ImportDialog open={importOpen} onClose={()=>setImportOpen(false)} deployment={deployment} onStarted={()=>{setToast({title:'Import started',text:'Pipeline progress is now visible on the Homepage.'});setView('home');}}/>
=======
    <TopNav view={view} setView={setView} deployments={deployments} currentDeployment={deployment} onDeploymentChange={switchDeployment} openSettings={()=>setSettings(true)} openHelp={()=>setHelp(true)} connections={connections}/>
    {view==='home' && <HomePage state={state} videos={videos} species={species} classifier={classifier} versions={versions} pipeline={pipeline} mission={mission} onContinue={()=>setView('review')} onImport={()=>setView('pipeline')} onSpecies={openSpecies} onRetrain={retrain}/>}
    {view==='pipeline' && <PipelinePage deployments={deployments} currentDeployment={deployment} currentMission={mission} videos={videos} state={state} pipeline={pipeline} setPipeline={setPipeline} onRefresh={refreshCore} onReviewResults={reviewPipelineResults} onToast={setToast}/>}
    {view==='review' && <ReviewPage key={`${deployment}-${mission}`} state={state} setState={setState} videos={videos} setVideos={setVideos} mission={mission} missions={missions} onMission={switchMission} onToast={setToast} onSpeciesRefresh={setSpecies}/>}
    {view==='species' && <SpeciesPage species={species} setSpecies={setSpecies} onToast={setToast} openId={speciesOpenId} setOpenId={setSpeciesOpenId} onReview={reviewObservation}/>}
    <Toast toast={toast} onClose={()=>setToast(null)}/><HelpDialog open={help} onClose={()=>setHelp(false)}/><SettingsDialog open={settings} onClose={()=>setSettings(false)} onReset={reset} onRetrain={retrain}/>
>>>>>>> 39fef3d (Add UI improvements and Tator export path)
  </div>;
}

ReactDOM.createRoot(document.getElementById('root')).render(<App/>);
