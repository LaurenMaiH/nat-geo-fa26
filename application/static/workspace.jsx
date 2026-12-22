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
// The classifier answers "unknown" when no guess reaches its confidence threshold: that's no suggestion
const suggestedName = suggestion => suggestion?.label && suggestion.label !== 'unknown' ? suggestion.label : null;
// Below that threshold it still ranks families and genera ([[name, probability], ...]): its best
// broad guess, family first (a family is always at least as likely as any genus in it)
const lowConfidenceGuess = suggestion => {
  if (!suggestion || suggestedName(suggestion)) return null;
  for (const level of ['family', 'genus']) {
    const ranked = Array.isArray(suggestion[level]) ? suggestion[level] : [];
    if (ranked.length) return {name:ranked[0][0], prob:ranked[0][1], level, others:ranked.slice(1).filter(([, q]) => q >= .05)};
  }
  return null;
};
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
  useEffect(() => { if (!toast) return; const id = setTimeout(onClose, toast.historyId || toast.undo ? 10000 : 4500); return () => clearTimeout(id); }, [toast]);
  if (!toast) return null;
  return <div className={`toast ${toast.error ? 'toast-error' : ''} ${toast.warn ? 'toast-warn' : ''}`} role="status"><span className="toast-symbol"><Icon name={toast.error || toast.warn ? 'alert' : 'check'} size={16}/></span><div><strong>{toast.error ? 'Something went wrong' : (toast.title || 'Saved')}</strong><p>{toast.error || toast.text}</p>{toast.historyId && onUndo && <button className="text-button toast-undo" onClick={() => onUndo(toast.historyId)}>Undo</button>}{toast.undo && <button className="text-button toast-undo" onClick={() => { onClose(); toast.undo(); }}>Undo</button>}</div><button className="icon-button" onClick={onClose} aria-label="Dismiss"><Icon name="close" size={15}/></button></div>;
}

const CONNECTION_IDS = ['backend','dropbox','tator','models'];
const CONNECTION_NEEDS = {
  backend: 'Everything',
  models: 'Running detection',
  dropbox: 'Expeditions with a Dropbox source',
  tator: 'Tator expeditions and Export to Tator',
};
const connectionTone = status => ['connected','ready'].includes(status) ? 'ready' : ['configured','download_required'].includes(status) ? 'warning' : 'offline';

function ProcessingIndicator({pipeline, onOpen}) {
  if (!pipeline?.running) return null;
  return <button className="processing-pill" onClick={onOpen} title="Open the detection pipeline"><i/>Processing{pipeline.mission_id && <span>{pipeline.mission_id}</span>}{pipeline.videos_total > 0 && <small>{pipeline.videos_done || 0} of {pipeline.videos_total}</small>}</button>;
}

function TopNav({view, setView, deployments, currentDeployment, onDeploymentChange, openSettings, openHelp, pipeline}) {
  const tabs = [
    ['home', 'Missions', 'home'],
    ['review', 'Review', 'review'],
    ['species', 'Species', 'species'],
  ];
  return <header className="top-nav">
    <nav aria-label="Primary navigation">{tabs.map(([id, label, icon]) => <button key={id} className={view === id ? 'active' : ''} onClick={() => setView(id)}><Icon name={icon} size={17}/>{label}</button>)}</nav>
    <div className="global-tools">
      <ProcessingIndicator pipeline={pipeline} onOpen={() => setView('pipeline')}/>
      <label className="deployment-picker"><span>Expedition</span><select value={currentDeployment} onChange={e => onDeploymentChange(e.target.value)} aria-label="Expedition">{!currentDeployment && <option value="" disabled>No expedition</option>}{deployments.map(d => <option value={d.deployment_id} key={d.deployment_id}>{d.deployment_id}</option>)}</select><Icon name="down" size={13}/></label>
      <button className="icon-button" onClick={openHelp} aria-label="Keyboard shortcuts"><Icon name="help"/></button>
      <button className={`icon-button ${view === 'settings' ? 'active' : ''}`} onClick={openSettings} aria-label="Settings"><Icon name="settings"/></button>
    </div>
  </header>;
}

function Metric({label, value, detail, accent}) {
  return <div className="metric"><span>{label}</span><strong className={accent ? `text-${accent}` : ''}>{value}</strong>{detail && <small>{detail}</small>}</div>;
}

function Progress({value, label}) {
  return <div className="progress-wrap"><div className="progress-label"><span>{label}</span><strong>{Math.round(value)}%</strong></div><div className="progress"><i style={{width:`${clamp(value, 0, 100)}%`}}/></div></div>;
}

// Missions: every mission folder in the open deployment, with its status and one next step.
// Review numbers exist only for the open mission (from `videos`); other missions are never switched to just to count.
function HomePage({deployment, mission, videos, pipeline, onAddFootage, onViewProgress, onReview, onOpenMission}) {
  const [missionRows, setMissionRows] = useState(null);   // null while loading
  useEffect(() => {
    if (!deployment) return setMissionRows([]);
    API.get(`/api/pipeline/missions?deployment_id=${encodeURIComponent(deployment)}`).then(setMissionRows).catch(()=>setMissionRows([]));
  }, [deployment, pipeline?.running, pipeline?.videos_done]);
  const plan = pipeline?.plan;
  const runningHere = !!(pipeline?.running && plan?.deployment_id === deployment);
  const rows = [...(missionRows || [])];
  // A run's mission folder may not exist yet in its first seconds
  if (runningHere && plan.mission_id && !rows.some(r => r.mission_id === plan.mission_id)) rows.push({mission_id: plan.mission_id, has_crops: false, n_embeddings: 0});
  const reviewed = videos.filter(v => v.status === 'approved').length;
  const rowState = row => {
    const noAnimals = row.has_crops && !row.n_embeddings;
    if (runningHere && row.mission_id === plan.mission_id) return [<span className="mission-status processing"><i/>Processing{pipeline.videos_total > 0 && <small>{pipeline.videos_done || 0} of {pipeline.videos_total}</small>}</span>, <Button variant="secondary" onClick={onViewProgress}>View progress</Button>];
    // The crops folder appears when a run starts; the embeddings file only once a video finishes
    if (!row.has_crops || !row.emb_path) return [<span className="mission-status muted">Not processed yet</span>, <Button variant="secondary" icon="play" onClick={() => onAddFootage(row.mission_id)}>Run detection</Button>];
    if (row.mission_id === mission) return [noAnimals ? <span className="mission-status muted">No animals detected</span> : <span className="mission-status"><span>{reviewed} of {videos.length} reviewed</span><span className="progress"><i style={{width: `${videos.length ? reviewed / videos.length * 100 : 0}%`}}/></span></span>, <Button variant="primary" onClick={onReview}>{reviewed ? 'Continue' : 'Review'}</Button>];
    return [<span className={`mission-status ${noAnimals ? 'muted' : ''}`}>{noAnimals ? 'No animals detected' : 'Processed'}</span>, <Button variant="secondary" onClick={() => onOpenMission(row.mission_id)}>Open</Button>];
  };
  const addFootage = <Button variant="primary" icon="plus" onClick={() => onAddFootage()}>Add footage</Button>;
  return <main className="page missions-page">
    <div className="page-intro"><div><h1>Missions</h1><p>{deployment || 'No expedition'} · {rows.length} mission{rows.length === 1 ? '' : 's'}</p></div>{rows.length > 0 && addFootage}</div>
    {missionRows === null ? null : rows.length ? <div className="surface missions-table-wrap"><table className="missions-table">
      <thead><tr><th>Mission</th><th>Status</th><th aria-label="Action"></th></tr></thead>
      <tbody>{rows.map(row => { const [status, action] = rowState(row); return <tr key={row.mission_id}><td><strong className="mono">{row.mission_id}</strong>{row.has_crops && row.emb_path && <small>{row.n_embeddings} track{row.n_embeddings === 1 ? '' : 's'}</small>}</td><td>{status}</td><td>{action}</td></tr>; })}</tbody>
    </table></div> : <EmptyState icon="pipeline" title="No missions yet" body="" action={addFootage}/>}
  </main>;
}

const PIPELINE_PHASES = ['starting', 'downloading', 'resizing', 'detecting', 'cropping', 'embedding', 'done'];

// The preflight result, shown inline in step 3 of the Add footage dialog
function RunConfirmation({plan}) {
  if (!plan) return null;
  return <div className="footage-preflight"><div className="run-confirm-grid"><div><span>Expedition</span><strong>{plan.deployment_id}</strong></div><div><span>Mission</span><strong>{plan.mission_id}</strong></div><div><span>Source</span><strong>{pretty(plan.source_type)}</strong></div><div><span>Videos found</span><strong>{plan.selected_count} selected</strong></div><div><span>To process</span><strong>{plan.queued_count}</strong></div><div><span>Already done, skipped</span><strong>{plan.skipped_count}</strong></div></div><div className="preflight-checks">{(plan.checks||[]).map(check=><div key={check.id} className={check.status}><span>{check.status==='ready'?<Icon name="check" size={14}/>:<Icon name="alert" size={14}/>}</span><div><strong>{check.label}</strong><small>{check.detail}</small></div></div>)}</div></div>;
}

const FOOTAGE_SOURCES = [
  ['dropbox', 'Dropbox', 'A mission folder', 'upload'],
  ['local', 'This computer', 'Opens your files', 'review'],
  ['tator', 'Tator', 'A project section', 'export'],
];
const SOURCE_ROOT_LABEL = {dropbox: 'Dropbox root', local: 'Folder', tator: 'Tator project ID'};

// Which videos a run processes: tick them one by one, shift-click for a range, or filter by name and
// select what's shown. Videos the mission already finished are marked and can't be ticked (the run skips them).
function VideoPicker({videos, done, selected, onChange, disabled}) {
  const [filter, setFilter] = useState('');
  const lastClicked = useRef(null);
  const doneSet = useMemo(() => new Set(done), [done]);
  const query = filter.trim().toLowerCase();
  const shown = query ? videos.filter(name => name.toLowerCase().includes(query)) : videos;
  const update = (names, on) => {
    const next = new Set(selected);
    names.filter(name => !doneSet.has(name)).forEach(name => on ? next.add(name) : next.delete(name));
    onChange(next);
  };
  const toggle = (name, shift) => {
    const from = shift && lastClicked.current !== null ? shown.indexOf(lastClicked.current) : -1;
    const to = shown.indexOf(name);
    lastClicked.current = name;
    update(from >= 0 ? shown.slice(Math.min(from, to), Math.max(from, to) + 1) : [name], !selected.has(name));
  };
  return <div className="video-picker">
    <div className="video-picker-head">
      <span><strong>{selected.size} of {videos.length} selected</strong>{doneSet.size>0&&` · ${doneSet.size} already done`}</span>
      <input type="search" value={filter} disabled={disabled} onChange={e=>setFilter(e.target.value)} placeholder="Filter by name" aria-label="Filter videos by name"/>
      <Button variant="ghost" disabled={disabled} onClick={()=>update(shown, true)}>{query?'Select shown':'Select all'}</Button>
      <Button variant="ghost" disabled={disabled} onClick={()=>update(shown, false)}>{query?'Clear shown':'Clear'}</Button>
    </div>
    <ul className="video-picker-list">{shown.map(name => {
      const isDone = doneSet.has(name);
      // A checkbox's change event comes from its click, so the click's Shift key is there
      return <li key={name}><label className={isDone?'done':''}><input type="checkbox" checked={!isDone && selected.has(name)} disabled={disabled||isDone} onChange={e=>toggle(name, e.nativeEvent.shiftKey)}/><span>{name}</span>{isDone&&<Badge tone="success">Done</Badge>}</label></li>;
    })}{!shown.length&&<li className="video-picker-empty">No videos match “{filter.trim()}”</li>}</ul>
    <small className="video-picker-hint">Shift-click to select a range</small>
  </div>;
}

// Add footage: pick a source, an expedition and a mission, then preflight and start a detection run.
// Any source works for any expedition; a mission keeps the source it was first run with.
// The form state, effects and handlers moved here from PipelinePage.
function AddFootageDialog({deployments, currentDeployment, currentMission, pipeline, onClose, onStarted}) {
  const [processedMissions, setProcessedMissions] = useState([]);
  const [sourceInfo, setSourceInfo] = useState({local_video_root:null, dropbox_configured:true, tator_configured:true});
  const [sourceVideos, setSourceVideos] = useState([]);
  const [doneVideos, setDoneVideos] = useState([]);                // already finished in this mission
  const [selectedVideos, setSelectedVideos] = useState(() => new Set());
  const [sections, setSections] = useState(null);                  // Tator sections; null until loaded
  const [sourceVideosLoading, setSourceVideosLoading] = useState(false);
  const [sourceVideosError, setSourceVideosError] = useState('');
  const [uploadingVideos, setUploadingVideos] = useState(false);
  const [pickedFiles, setPickedFiles] = useState([]);              // chosen on this computer; uploaded on Start
  const [uploadedVideoCount, setUploadedVideoCount] = useState(0);
  const [preflight, setPreflight] = useState(null);
  const [checkingSetup, setCheckingSetup] = useState(false);
  const [startingPipeline, setStartingPipeline] = useState(false);
  const [config, setConfig] = useState({
    deployment_id: currentDeployment || '__new__', new_deployment_id: '', source_type: currentDeployment ? null : 'dropbox', source_root: '',
    mission_id: currentMission || '', mission_path: '', conf_threshold: .15,
    iou_threshold: .70, min_track_len: 3, crops_per_track: 3,
  });
  const [startError, setStartError] = useState('');
  const localPickerRef = useRef(null);

  useEffect(() => { API.get('/api/video-sources').then(setSourceInfo).catch(()=>{}); }, []);

  const isNewDeployment = config.deployment_id === '__new__';
  const effectiveDeploymentId = isNewDeployment ? config.new_deployment_id.trim() : config.deployment_id;
  const selectedDeployment = deployments.find(d=>d.deployment_id===config.deployment_id);
  // Each mission keeps the source it was first run with; a new mission starts from the expedition's
  const missionRow = processedMissions.find(m => m.mission_id === config.mission_id.trim());
  const baseSource = isNewDeployment ? null
    : missionRow?.source || {type: selectedDeployment?.source_type || 'dropbox', root: selectedDeployment?.source_root || ''};
  const sourceType = config.source_type || baseSource?.type || 'dropbox';
  const usesBase = !!baseSource && sourceType === baseSource.type;   // the back end fills in the root
  const sourceRoot = usesBase ? baseSource.root : config.source_root;
  const running = !!pipeline?.running;
  const busy = checkingSetup || startingPipeline;

  useEffect(() => {
    if (!effectiveDeploymentId || isNewDeployment) return setProcessedMissions([]);
    API.get(`/api/pipeline/missions?deployment_id=${encodeURIComponent(effectiveDeploymentId)}`).then(setProcessedMissions).catch(()=>setProcessedMissions([]));
  }, [effectiveDeploymentId, isNewDeployment]);
  useEffect(() => { setPreflight(null); }, [effectiveDeploymentId, config.mission_id, config.mission_path, selectedVideos, sourceType, sourceRoot, pickedFiles, config.conf_threshold, config.iou_threshold, config.min_track_len, config.crops_per_track]);
  useEffect(() => { setSections(null); }, [sourceType, sourceRoot]);
  // The video list for the picker (Dropbox and Tator; files from this computer are picked directly).
  // A Tator project lists without a Mission ID; Dropbox's default folder is named after the mission.
  useEffect(() => {
    const missionId = config.mission_id.trim();
    const canList = !!sourceRoot && (sourceType === 'tator' || (sourceType === 'dropbox' && (!!missionId || !!config.mission_path.trim())));
    if (!canList) { setSourceVideos([]); setDoneVideos([]); setSourceVideosError(''); return; }
    let cancelled = false;
    const timer = setTimeout(async () => {
      setSourceVideosLoading(true);
      try {
        const result = await API.post('/api/pipeline/source-videos', {
          deployment_id: effectiveDeploymentId, mission_id: missionId,
          source_type: sourceType, source_root: usesBase ? '' : sourceRoot, mission_path: config.mission_path,
        });
        if (cancelled) return;
        const videos = result.videos || [], done = result.done || [];
        setSourceVideos(videos); setDoneVideos(done); setSourceVideosError('');
        if (sourceType === 'tator') setSections(result.sections || []);
        // Keep what was ticked if it's still listed; otherwise everything not yet done
        setSelectedVideos(previous => { const todo = videos.filter(name => !done.includes(name)); const kept = todo.filter(name => previous.has(name)); return new Set(kept.length ? kept : todo); });
      } catch (error) { if (!cancelled) { setSourceVideos([]); setDoneVideos([]); setSourceVideosError(error.message); } }
      finally { if (!cancelled) setSourceVideosLoading(false); }
    }, 300);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [effectiveDeploymentId, config.mission_id, config.mission_path, sourceType, sourceRoot, usesBase]);
  const pickerActive = sourceType !== 'local' && sourceVideos.length > 0;
  const todoCount = sourceVideos.length - doneVideos.length;
  const partialSelection = pickerActive && selectedVideos.size < todoCount;   // otherwise the run takes every video, as before

  // What preflight and start receive; an empty root means "the mission's (or expedition's) own source"
  const runBody = (extra = {}) => ({...config, deployment_id:effectiveDeploymentId, source_type:sourceType,
    source_root: usesBase ? '' : config.source_root, mission_path: sourceType === 'local' ? '' : config.mission_path,
    selected_videos: partialSelection ? sourceVideos.filter(name => selectedVideos.has(name)) : undefined, ...extra});
  const checkSetup = async (extra) => {
    setCheckingSetup(true); setStartError('');
    try {
      const plan = await API.post('/api/pipeline/preflight', runBody(extra));
      setPreflight(plan); return plan;
    } catch(error) { setPreflight(null); setStartError(error.message); return null; }
    finally { setCheckingSetup(false); }
  };
  const startPipeline = async (plan, extra) => {
    setStartError('');
    if (!effectiveDeploymentId || !config.mission_id.trim()) return;
    setStartingPipeline(true);
    try {
      await API.post('/api/pipeline/start', runBody(extra));
      onStarted(plan);
    } catch(error) { setStartError(error.message); }
    finally { setStartingPipeline(false); }
  };
  // One button: upload any picked files into the mission's folder, run the preflight, show its result, then start
  const startDetection = async () => {
    let extra = {};
    if (sourceType === 'local' && pickedFiles.length) {
      setUploadingVideos(true); setStartError('');
      try {
        const body = new FormData();
        body.append('deployment_id', effectiveDeploymentId); body.append('mission_id', config.mission_id.trim());
        pickedFiles.forEach(file => body.append('videos', file, file.name));
        const result = await API.upload('/api/pipeline/local-upload', body);
        extra = {source_type:'local', source_root:result.source_root};
        setConfig(previous => ({...previous, ...extra})); setUploadedVideoCount(result.n_videos || pickedFiles.length); setPickedFiles([]);
      } catch(error) { return setStartError(error.message); }
      finally { setUploadingVideos(false); }
    }
    const plan = await checkSetup(extra);
    if (!plan?.ok) return;
    if (!plan.queued_count) return setStartError(`Nothing to process: the ${plan.selected_count} selected video${plan.selected_count===1?' is':'s are'} already done.`);
    await startPipeline(plan, extra);
  };
  const changeSourceType = value => {
    setSourceVideos([]); setPickedFiles([]); setUploadedVideoCount(0);
    setConfig(previous => ({...previous, source_type:value, source_root:'', mission_path:''}));
  };
  const pickSource = id => {
    if (id === 'local') localPickerRef.current?.click();     // synchronous, so one click opens the file explorer
    if (id !== sourceType) changeSourceType(id);
  };
  const pickLocalFiles = event => {
    const files = [...(event.target.files || [])];
    event.target.value = '';
    if (!files.length) return;
    setPickedFiles(files); setUploadedVideoCount(0); setStartError('');
    setConfig(previous => ({...previous, source_type:'local', source_root:''}));
  };
  const close = () => { if (!busy && !uploadingVideos) onClose(); };
  // Focus moves into the dialog while it's open and back to whatever opened it afterwards
  const dialogRef = useRef(null);
  useEffect(() => { const opener = document.activeElement; dialogRef.current?.focus(); return () => { if (opener?.isConnected) opener.focus(); }; }, []);

  const missionPathField = sourceType === 'tator'
    ? (sections === null && sourceVideosError
      // The project's sections couldn't be listed: a section can still be typed by name or ID
      ? <label className="field"><span>Tator section <small>optional</small></span><input value={config.mission_path} disabled={running} onChange={e=>setConfig(p=>({...p,mission_path:e.target.value}))} placeholder="Section name or ID"/></label>
      : <label className="field"><span>Tator section</span><select value={config.mission_path} disabled={running||!sourceRoot} onChange={e=>setConfig(p=>({...p,mission_path:e.target.value}))}><option value="">All videos in the project</option>{(sections||[]).map(s=><option key={s.id} value={s.name}>{s.name}</option>)}{config.mission_path&&!(sections||[]).some(s=>s.name===config.mission_path)&&<option value={config.mission_path}>{config.mission_path}</option>}</select></label>)
    : <label className="field"><span>Dropbox path <small>optional</small></span><input value={config.mission_path} disabled={running} onChange={e=>setConfig(p=>({...p,mission_path:e.target.value}))} placeholder={`${sourceRoot||'/ExpeditionFolder'}/{mission_id}/Video`}/></label>;
  const fileCount = pickedFiles.length || uploadedVideoCount;
  let sourceFields;
  if (sourceType === 'local') sourceFields = <div className="local-video-picker"><Button variant="secondary" icon="upload" onClick={()=>localPickerRef.current?.click()} disabled={running||uploadingVideos}>{fileCount?'Change files':'Choose files'}</Button><span>{pickedFiles.length?`${pickedFiles.length} video${pickedFiles.length===1?'':'s'} selected`:uploadedVideoCount?`${uploadedVideoCount} video${uploadedVideoCount===1?'':'s'} uploaded`:usesBase&&missionRow?'Choose more videos, or start to re-run the ones already uploaded':'Select one or more videos from this computer'}</span></div>;
  else if (usesBase) sourceFields = <><label className="field"><span>{SOURCE_ROOT_LABEL[sourceType]}</span><input value={sourceRoot} readOnly/></label>{missionPathField}</>;
  else if (sourceType === 'tator') sourceFields = <><label className="field"><span>Tator project ID</span><input inputMode="numeric" value={config.source_root} disabled={running} onChange={e=>setConfig(p=>({...p,source_root:e.target.value.replace(/\D/g,''),mission_path:''}))} placeholder="e.g. 123"/></label>{missionPathField}</>;
  else sourceFields = <><label className="field"><span>Dropbox root</span><input value={config.source_root} disabled={running} onChange={e=>setConfig(p=>({...p,source_root:e.target.value}))} placeholder="/ExpeditionFolder"/></label>{missionPathField}</>;
  const credentialAlert = sourceType==='dropbox' && !sourceInfo.dropbox_configured
    ? <div className="inline-alert"><Icon name="alert" size={16}/><span>Dropbox credentials are not configured on this machine.</span></div>
    : sourceType==='tator' && sourceInfo.tator_configured === false
    ? <div className="inline-alert"><Icon name="alert" size={16}/><span>Tator token is not configured on this machine. Add TATOR_TOKEN to .env and restart.</span></div>
    : null;

  // Keys stop here, so Review's A/R/U/arrow and the player's Space shortcuts can't fire behind the dialog
  return <div className="modal-backdrop" onMouseDown={e=>e.target===e.currentTarget&&close()} onKeyDown={e=>{e.stopPropagation(); if (e.key === 'Escape') close();}}><div className="modal footage-dialog" role="dialog" aria-modal="true" aria-labelledby="footage-title" tabIndex={-1} ref={dialogRef}>
    <div className="modal-header"><h2 id="footage-title">Add footage</h2><button className="icon-button" disabled={busy||uploadingVideos} onClick={close} aria-label="Close"><Icon name="close"/></button></div>
    <input ref={localPickerRef} className="footage-file-input" type="file" accept="video/mp4,video/quicktime,.mp4,.mov" multiple onChange={pickLocalFiles}/>
    <div className="footage-body">
      <section className="footage-step"><h3><span>1</span>Where is the footage?</h3>
        <div className="source-choice">{FOOTAGE_SOURCES.map(([id, label, hint, icon]) => {
          const active = sourceType === id;
          return <button key={id} className={active?'active':''} aria-pressed={active} disabled={running} onClick={()=>pickSource(id)}><Icon name={icon} size={18}/><span><strong>{label}</strong><small>{hint}</small></span></button>;
        })}</div>
      </section>
      <section className="footage-step"><h3><span>2</span>Which videos?</h3>
        {sourceFields}
        {credentialAlert}
        <div className="footage-pair">
          <div className="footage-stack">
            <label className="field"><span>Expedition</span><select value={config.deployment_id} disabled={running} onChange={e=>{const id=e.target.value; setPickedFiles([]); setUploadedVideoCount(0); setConfig(p=>({...p,deployment_id:id,source_type:id==='__new__'?'dropbox':null,source_root:'',mission_path:''}));}}><option value="" disabled>Select expedition…</option>{deployments.map(d=><option key={d.deployment_id} value={d.deployment_id}>{d.deployment_id} · {d.source_type==='local'?'Local':d.source_type==='tator'?'Tator':'Dropbox'}</option>)}<option value="__new__">New expedition…</option></select></label>
            {isNewDeployment && <label className="field"><span>Expedition name</span><input value={config.new_deployment_id} disabled={running} onChange={e=>setConfig(p=>({...p,new_deployment_id:e.target.value.replace(/[^A-Za-z0-9_-]/g,'')}))} placeholder="e.g. Reef_Survey_2026"/></label>}
          </div>
          <label className="field"><span>Mission ID</span><input list="pipeline-mission-ids" value={config.mission_id} disabled={running} onChange={e=>setConfig(p=>({...p,mission_id:e.target.value.replace(/[^A-Za-z0-9_-]/g,'')}))} placeholder="Type or choose a mission ID"/><datalist id="pipeline-mission-ids">{processedMissions.map(m=><option key={m.mission_id} value={m.mission_id}/>)}</datalist></label>
        </div>
        <div>
          {sourceType !== 'local' && <div className="footage-videos"><span>Videos {sourceVideosLoading&&<small>Loading…</small>}</span>
            {sourceVideosError ? <div className="inline-alert"><Icon name="alert" size={16}/><span>{sourceVideosError}</span></div>
              : pickerActive ? <VideoPicker videos={sourceVideos} done={doneVideos} selected={selectedVideos} onChange={setSelectedVideos} disabled={running||sourceVideosLoading}/>
              : <small className="video-picker-note">{sourceVideosLoading ? 'Loading videos…' : !sourceRoot ? `Enter the ${sourceType==='tator'?'Tator project ID':'Dropbox root'} to see its videos.` : sourceType==='dropbox' && !config.mission_id.trim() && !config.mission_path.trim() ? 'Enter a Mission ID to see its videos.' : 'No videos found here.'}</small>}
          </div>}
          <details className="pipeline-settings"><summary>Advanced settings <Icon name="down" size={15}/></summary><div className="pipeline-settings-body"><div className="pipeline-range"><label><span>Detection confidence</span><output>{config.conf_threshold.toFixed(2)}</output></label><input type="range" min=".01" max=".9" step=".01" value={config.conf_threshold} disabled={running} onChange={e=>setConfig(p=>({...p,conf_threshold:+e.target.value}))}/></div><div className="pipeline-range"><label><span>Tracking IoU threshold</span><output>{config.iou_threshold.toFixed(2)}</output></label><input type="range" min=".1" max=".9" step=".05" value={config.iou_threshold} disabled={running} onChange={e=>setConfig(p=>({...p,iou_threshold:+e.target.value}))}/></div><div className="pipeline-number-grid"><label className="field"><span>Minimum track length</span><input type="number" min="1" max="20" value={config.min_track_len} disabled={running} onChange={e=>setConfig(p=>({...p,min_track_len:+e.target.value}))}/></label><label className="field"><span>Crops per track</span><input type="number" min="1" max="5" value={config.crops_per_track} disabled={running} onChange={e=>setConfig(p=>({...p,crops_per_track:+e.target.value}))}/></label></div></div></details>
        </div>
      </section>
      <section className="footage-step"><h3><span>3</span>Check and start</h3>
        <RunConfirmation plan={preflight}/>
        {startError&&<div className="inline-alert"><Icon name="alert" size={16}/><span>{startError}</span></div>}
        {running&&<div className="inline-alert warning"><Icon name="alert" size={16}/><span>A detection run is already going{pipeline.mission_id?` (${pipeline.mission_id})`:''}. Start another when it finishes.</span></div>}
        <div className="footage-actions"><Button variant="ghost" disabled={busy||uploadingVideos} onClick={close}>Cancel</Button><Button variant="primary" icon="play" disabled={running||busy||uploadingVideos||!effectiveDeploymentId||!config.mission_id.trim()||(!sourceRoot&&!pickedFiles.length)||(pickerActive&&todoCount>0&&!selectedVideos.size)} onClick={startDetection}>{pickerActive&&todoCount>0&&!selectedVideos.size?'Select at least one video':uploadingVideos?`Uploading ${pickedFiles.length} video${pickedFiles.length===1?'':'s'}…`:checkingSetup?'Checking…':startingPipeline?'Starting…':'Start detection'}</Button></div>
      </section>
    </div>
  </div></div>;
}

// Processing: the detection run in progress, or a short summary of the last one.
function PipelinePage({pipeline, setPipeline, onReviewResults, onAddFootage, onBack}) {
  const [status, setStatus] = useState(pipeline);
  const [log, setLog] = useState([]);
  const [startError, setStartError] = useState('');
  const [stopRequested, setStopRequested] = useState(false);
  const logRef = useRef(null);

  useEffect(() => { setStatus(pipeline); }, [pipeline]);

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
  useEffect(() => { if (!status?.running) setStopRequested(false); }, [status?.running]);   // the refresh on 'done' now lives in App
  useEffect(() => { if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight; }, [log]);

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
  const plan = status?.plan;
  const finished = status?.videos_done || 0;
  const reviewButton = plan && finished > 0 && <Button variant="secondary" icon="review" onClick={()=>onReviewResults(plan.deployment_id, plan.mission_id, null)}>Review finished videos</Button>;
  const errorAlert = startError && <div className="inline-alert"><Icon name="alert" size={16}/><span>{startError}</span></div>;
  const errorsCard = status?.errors?.length>0&&<section className="surface pipeline-errors"><div className="pipeline-card-heading"><div><span className="eyebrow">Needs attention</span><h2>Processing errors</h2></div><Badge tone="error">{status.errors.length} errors</Badge></div>{status.errors.map((error,index)=><div key={`${error.video}-${index}`}><strong className="mono">{error.video}</strong><span>{error.error}</span></div>)}</section>;

  return <main className="page processing-page">
    <button className="text-button back-link" onClick={onBack}>← Missions</button>
    {running ? <>
      <div className="page-intro"><div><h1>Processing {plan?.mission_id || status?.mission_id}</h1>{plan&&<p>{plan.deployment_id} · {plan.source_description}</p>}</div><div className="page-actions">{reviewButton}<Button variant="danger" onClick={stopPipeline} disabled={stopRequested}>{stopRequested?'Stopping after current video…':'Stop after current video'}</Button></div></div>
      {errorAlert}
      <section className="surface pipeline-stage-card"><div className="pipeline-stage-header"><div><span className="eyebrow">Live workflow</span><h2>Processing progress</h2></div><Progress value={overallProgress} label={`${status?.videos_done||0} of ${status?.videos_total||0} videos`}/></div><div className="pipeline-stage-list">{stageDefinitions.map((definition,index)=>{const phase=stageState(definition);return <React.Fragment key={definition.name}><div className={`pipeline-stage-item ${phase}`}><span>{phase==='complete'?<Icon name="check" size={14}/>:phase==='failed'?<Icon name="alert" size={14}/>:index+1}</span><div><strong>{definition.name}</strong></div></div>{index<stageDefinitions.length-1&&<i className={`pipeline-stage-connector ${phase==='complete'?'complete':''}`}/>}</React.Fragment>})}</div>{status?.current_video&&<div className="pipeline-current-video"><div><span>Currently processing</span><strong className="mono">{status.current_video}</strong></div>{status.frame_progress&&<div><span>Frame progress</span><strong className="mono">{status.frame_progress.current.toLocaleString()} / {status.frame_progress.total.toLocaleString()}</strong></div>}<div><span>Active stage</span><strong>{pretty(status.current_stage)}</strong></div></div>}</section>
      {status?.embedding_weights&&status.embedding_weights!=='finetuned'&&<div className="inline-alert warning"><Icon name="alert" size={16}/><span>{status.embedding_weights==='placeholder'?'No embedding model loaded; processing stopped safely.':'Pretrained BioCLIP weights were used instead of the fine-tuned checkpoint.'}</span></div>}
      {status?.queue?.length>0&&<section className="surface pipeline-queue-card"><div className="pipeline-card-heading"><div><span className="eyebrow">Per-video status</span><h2>Processing queue</h2></div><Badge tone="info">{status.queue.length} videos</Badge></div><div className="pipeline-queue-list">{status.queue.map((item,index)=><div key={item.name} className={item.status}><span>{item.status==='complete'?<Icon name="check" size={13}/>:item.status==='failed'?<Icon name="alert" size={13}/>:String(index+1).padStart(2,'0')}</span><strong className="mono">{item.name}</strong><Badge tone={item.status==='complete'?'success':item.status==='processing'?'info':item.status==='failed'?'error':'neutral'}>{pretty(item.status)}</Badge>{item.tracks!=null&&<small>{item.tracks} tracks</small>}</div>)}</div></section>}
      {errorsCard}
      <details className="surface pipeline-log" open={false}><summary><div><span className="eyebrow">Technical details</span><h2>Processing log</h2></div><span>{log.length} entries <Icon name="down" size={15}/></span></summary><div ref={logRef} className="pipeline-log-window">{log.length?log.map((line,index)=><div key={index} className={line.includes('FATAL')||line.includes('ERROR')?'error':line.includes('✓')?'success':line.includes('→')?'active':''}>{line}</div>):<span>No output yet. Run the pipeline to begin.</span>}</div></details>
    </> : <>
      <EmptyState icon="pipeline" title="Nothing is processing" body={plan ? `Last run: ${plan.mission_id} · ${finished} of ${status?.videos_total || 0} videos done` : ''} action={<div className="page-actions"><Button variant="primary" icon="plus" onClick={onAddFootage}>Add footage</Button>{reviewButton}</div>}/>
      {errorAlert}
      {errorsCard}
    </>}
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
    <label className="speed-control">Speed <select value={speed} onChange={e => onSpeed(+e.target.value)}><option value=".5">0.5×</option><option value="1">1×</option><option value="1.5">1.5×</option><option value="2">2×</option></select></label>
  </div>;
}

// A row's … menu: Rename and Delete cluster. Closes on a click elsewhere or Escape.
function RowMenu({label, items}) {
  const [open, setOpen] = useState(false);
  const ref = useRef(null);
  useEffect(() => {
    if (!open) return;
    const away = e => { if (!ref.current?.contains(e.target)) setOpen(false); };
    const escape = e => { if (e.key === 'Escape') setOpen(false); };
    document.addEventListener('mousedown', away); document.addEventListener('keydown', escape);
    return () => { document.removeEventListener('mousedown', away); document.removeEventListener('keydown', escape); };
  }, [open]);
  return <div className="row-menu" ref={ref} onClick={e => e.stopPropagation()}>
    <button className="icon-button" aria-label={label} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(o => !o)}><Icon name="more"/></button>
    {open && <div className="row-menu-list" role="menu">{items.map(item => <button key={item.label} role="menuitem" className={item.danger ? 'danger' : ''} onClick={() => { setOpen(false); item.onClick(); }}>{item.label}</button>)}</div>}
  </div>;
}

// Crops: click to select (and jump to the footage), drag one, or the whole selection, onto another
// cluster or the New cluster zone, or act on the selection from the bar above the list
const TRACK_DRAG = 'application/x-natgeo-tracks';
function ClusterStrip({clusters, tracks, selected, onSelect, onSeek, onTrackSelect, selectedTracks, onExpand, onNotAnimal, onRename, onMoveTracks, onSplitTracks, onRemoveTracks, onClearSelection}) {
  const current = clusters.filter(c => c.track_keys?.some(k => tracks.some(t => t.track_key === k)));
  const [expanded, setExpanded] = useState(() => new Set());     // rows showing every crop
  const [dragKeys, setDragKeys] = useState(null);
  const [dropTarget, setDropTarget] = useState(null);             // a cluster id, or 'new'
  const dragging = useRef(false);
  const startDrag = (e, key) => {
    const keys = selectedTracks.has(key) ? [...selectedTracks] : [key];
    e.dataTransfer.setData(TRACK_DRAG, JSON.stringify(keys)); e.dataTransfer.effectAllowed = 'move';
    dragging.current = true;
    // After dragstart (Chrome cancels a drag whose page changes during it), unless it already ended
    setTimeout(() => { if (dragging.current) setDragKeys(keys); });
  };
  const endDrag = () => { dragging.current = false; setDragKeys(null); setDropTarget(null); };
  const dropProps = target => ({
    onDragEnter: e => { if (dragKeys) e.preventDefault(); },
    onDragOver: e => { if (!dragKeys) return; e.preventDefault(); e.dataTransfer.dropEffect = 'move'; if (dropTarget !== target) setDropTarget(target); },
    onDragLeave: e => { if (!e.currentTarget.contains(e.relatedTarget)) setDropTarget(t => t === target ? null : t); },
    onDrop: e => { e.preventDefault(); const keys = dragKeys; endDrag(); if (keys?.length) target === 'new' ? onSplitTracks(keys) : onMoveTracks(target, keys); },
  });
  const toggleExpanded = id => setExpanded(prev => { const next = new Set(prev); next.has(id) ? next.delete(id) : next.add(id); return next; });
  return <section className="cluster-strip"><div className="strip-heading"><div><span className="eyebrow">Current video</span><h2>Detected clusters <Badge tone="neutral">{current.length}</Badge></h2></div>{dragKeys
      ? <div className={`new-cluster-zone ${dropTarget === 'new' ? 'over' : ''}`} {...dropProps('new')}>Drop here for a new cluster</div>
      : <button className="text-button" onClick={onExpand}>Browse mission clusters <Icon name="chevron" size={14}/></button>}</div>
    {selectedTracks.size > 0 && <div className="selection-bar" role="toolbar" aria-label="Selected crops">
        <strong>{selectedTracks.size} selected</strong>
        <select value="" onChange={e => { if (e.target.value) onMoveTracks(e.target.value); }} aria-label="Move the selected crops to"><option value="">Move to…</option>{clusters.map(c => <option key={c.id} value={c.id}>{c.name}</option>)}</select>
        <Button variant="ghost" onClick={() => onSplitTracks([...selectedTracks])}>New cluster</Button>
        <Button variant="ghost" onClick={() => onRemoveTracks([...selectedTracks])}>Remove</Button>
        <Button variant="ghost" onClick={onClearSelection}>Clear</Button>
      </div>}
    <div className="cluster-list">{current.map(cluster => {
      const clusterTracks = tracks.filter(t => t.cluster_id === cluster.id);
      const showAll = expanded.has(cluster.id);
      const sample = showAll ? clusterTracks : clusterTracks.slice(0,3);
      const status = cluster.verification_status;
      return <article key={cluster.id} className={`cluster-row ${selected === cluster.id ? 'selected' : ''} ${dropTarget === cluster.id ? 'drop-target' : ''}`} onClick={() => onSelect(cluster.id)} {...dropProps(cluster.id)}>
        <div className="cluster-color" style={{background:cluster.color}}/>
        <div className="crop-stack">{sample.map((track, i) => <button key={track.track_key} draggable onDragStart={e => startDrag(e, track.track_key)} onDragEnd={endDrag} className={selectedTracks.has(track.track_key) ? 'selected' : ''} onClick={e => {e.stopPropagation(); onTrackSelect(track.track_key); onSeek(track.first_frame);}} title={`Track ${track.track_id} · click to select and jump to footage, or drag to another cluster`}><img src={cropUrl(track.track_key, i < 3 ? {variant:['early','mid','late'][i]} : {})} draggable={false}/><span>#{track.track_id}</span></button>)}
          {clusterTracks.length > 3 && <button className="crop-more" onClick={e => {e.stopPropagation(); toggleExpanded(cluster.id);}}>{showAll ? 'Show fewer' : `+${clusterTracks.length - 3} more`}</button>}</div>
        <div className="cluster-copy"><span className="cluster-id">{cluster.id.replace('cluster_','CL-')}</span><strong><i>{cluster.name}</i></strong><small>{clusterTracks.length} tracks in video · {cluster.track_keys?.length || 0} in mission</small></div>
        <div className="cluster-prediction">{suggestedName(cluster.suggestion) && !cluster.taxonomy && <><span>AI suggestion</span><strong><i>{cluster.suggestion.label}</i></strong></>}{!cluster.taxonomy && lowConfidenceGuess(cluster.suggestion) && <><span>Best guess · low confidence</span><strong className="low-confidence"><i>{lowConfidenceGuess(cluster.suggestion).name}</i></strong></>}{cluster.taxonomy && <><span>Human identification</span><strong><i>{cluster.taxonomy.scientificName}</i></strong></>}</div>
        <div className="cluster-row-side"><Badge tone={status === 'verified' ? 'success' : status === 'uncertain' ? 'warning' : 'neutral'}>{status === 'verified' ? 'Verified' : status === 'uncertain' ? 'Uncertain' : 'Needs review'}</Badge></div>
        <RowMenu label={`Actions for ${cluster.name}`} items={[{label:'Rename…', onClick:() => onRename(cluster)}, ...(cluster.id !== 'noise' ? [{label:'Delete cluster', danger:true, onClick:() => onNotAnimal(cluster)}] : [])]}/>
      </article>;
    })}</div>
    {!current.length && <EmptyState icon="review" title="No clusters in this video" body="This clip has no organism tracks available for review."/>}
  </section>;
}

function ClassificationPanel({cluster, tracks, selectedTracks, onConfirm, onReject, onUncertain, collapsed, setCollapsed}) {
  if (collapsed) return <aside className="classification-panel collapsed"><button className="icon-button" onClick={() => setCollapsed(false)} aria-label="Expand classification panel"><Icon name="chevron"/></button><span>Classification</span></aside>;
  if (!cluster) return <aside className="classification-panel"><div className="panel-heading"><div><span className="eyebrow">Classification</span><h2>No cluster selected</h2></div></div><EmptyState title="Select a cluster" body="Choose a cluster below the video to inspect its prediction and taxonomy."/></aside>;
  const representative = cluster.representative || cluster.track_keys?.[0];
  const suggestion = cluster.suggestion || {};
  const taxonomy = cluster.taxonomy || {};
  const suggested = suggestedName(suggestion);
  const human = cluster.label_source?.startsWith('human');
  const name = taxonomy.scientificName || suggested || cluster.name;
  const confidence = suggested ? suggestion.prob : null;
  // Nothing to confirm or reject: the main action is naming it (the same dialog as R)
  const unnamed = !suggested && !taxonomy.scientificName && AUTO_NAME.test(cluster.name || '');
  const guess = unnamed ? lowConfidenceGuess(suggestion) : null;
  const useGuess = () => onConfirm({taxonomy:{scientificName:guess.name, taxonRank:pretty(guess.level), ...(guess.level === 'family' ? {family:guess.name} : {})}});
  return <aside className="classification-panel">
    <div className="panel-heading"><div><span className="eyebrow">Classification</span><h2>{cluster.id.replace('cluster_','Cluster ')}</h2></div><button className="icon-button" onClick={() => setCollapsed(true)} aria-label="Collapse classification panel"><Icon name="close" size={15}/></button></div>
    <div className="classification-scroll">
      <div className="hero-crop">{representative ? <img src={cropUrl(representative)}/> : <span><Icon name="species" size={28}/></span>}{(human || suggested || guess) && <div><Badge tone={human ? 'success' : guess ? 'warning' : 'info'}>{human ? 'Human identified' : guess ? 'Low confidence' : 'AI prediction'}</Badge></div>}</div>
      {guess
        ? <div className="prediction-block"><span>Best guess · low confidence</span><h2><i>{guess.name}</i></h2><div className="prediction-meta"><span>{pretty(guess.level)}</span><span>{Math.round(guess.prob*100)}% confidence</span></div>{guess.others.length > 0 && <small className="prediction-alternatives">or {guess.others.map(([n, q]) => `${n} ${Math.round(q*100)}%`).join(' · ')}</small>}</div>
        : <div className="prediction-block"><span>{human ? 'Current identification' : !suggested ? 'No model suggestion' : cluster.verification_status === 'verified' ? 'Model suggestion' : 'Model suggestion · not yet verified'}</span><h2><i>{name || 'No suggestion'}</i></h2><div className="prediction-meta"><span>{taxonomy.taxonRank || suggestion.level || 'Unranked'}</span>{confidence != null && <span>{Math.round(confidence*100)}% confidence</span>}</div></div>}
      <dl className="classification-facts"><div><dt>Verification</dt><dd><Badge tone={cluster.verification_status === 'verified' ? 'success' : cluster.verification_status === 'uncertain' ? 'warning' : 'neutral'}>{pretty(cluster.verification_status || 'Not reviewed')}</Badge></dd></div><div><dt>Associated tracks</dt><dd>{cluster.track_keys?.length || 0} in this mission</dd></div><div><dt>Selected tracks</dt><dd>{selectedTracks.size || 'None'}</dd></div></dl>
      <details className="disclosure"><summary>Taxonomy <Icon name="down" size={14}/></summary><dl>{['family','genus','species'].map(k => {
        // The model gives each level as its top guesses, [[name, probability], ...], best first
        const guesses = !taxonomy[k] && Array.isArray(suggestion[k]) && suggestion[k].length ? suggestion[k] : null;
        const percent = p => p >= .995 ? '>99%' : p < .01 ? '<1%' : `${Math.round(p*100)}%`;
        const others = guesses ? guesses.slice(1).filter(([, p]) => p >= .01) : [];
        return <div key={k}><dt>{pretty(k)}</dt><dd>{guesses
          ? <><i>{guesses[0][0]}</i><small>{percent(guesses[0][1])}</small>{others.length > 0 && <small className="taxon-alternatives">also {others.map(([n, p]) => `${n} ${percent(p)}`).join(' · ')}</small>}</>
          : <i>{taxonomy[k] || suggestion[k] || 'Not available'}</i>}</dd></div>;
      })}</dl></details>
      {cluster.original_prediction && <details className="disclosure"><summary>Original model prediction <Icon name="down" size={14}/></summary><p><i>{cluster.original_prediction.label}</i> · {cluster.original_prediction.confidence != null ? `${Math.round(cluster.original_prediction.confidence*100)}%` : 'confidence not available'}</p></details>}
    </div>
    <div className="classification-actions">{unnamed
      ? <><Button variant="primary" onClick={onReject}>Name this cluster <kbd>R</kbd></Button><div>{guess && <Button variant="secondary" onClick={useGuess}>Use {guess.name}</Button>}<Button variant="ghost" onClick={onUncertain}>Mark Uncertain <kbd>U</kbd></Button></div></>
      : <><Button variant="primary" onClick={() => onConfirm()}>Confirm Label <kbd>A</kbd></Button><div><Button variant="secondary" onClick={onReject}>Reject Label <kbd>R</kbd></Button><Button variant="ghost" onClick={onUncertain}>Mark Uncertain <kbd>U</kbd></Button></div></>}<p className="hint shortcut-hint">U marks uncertain · Space plays or pauses · ← → changes video</p></div>
  </aside>;
}

function InitializeReview({videos, onInitialize, loading}) {
  const [seed, setSeed] = useState(() => videos.find(v => v.track_count)?.name || '');
  if (!videos.some(v => v.track_count)) return <div className="initialize-review"><EmptyState icon="review" title="No animals detected in this mission" body={`Detection found nothing in ${videos.length === 1 ? 'its video' : `its ${videos.length} videos`}, so there is nothing to review. Open another mission from Missions.`}/></div>;
  return <div className="initialize-review"><EmptyState icon="review" title="Prepare this mission for review" body="Choose a video with detections to initialize clustering for the whole mission." action={<div className="initialize-form"><label className="field"><span>Seed video</span><select value={seed} onChange={e => setSeed(e.target.value)}>{videos.filter(v => v.track_count).map(v => <option key={v.name} value={v.name}>{v.name} · {v.track_count} tracks</option>)}</select></label><Button variant="primary" disabled={!seed || loading} onClick={() => onInitialize({seed_video:seed, min_cluster_size:2, min_samples:1})}>{loading ? 'Initializing…' : 'Initialize review'}</Button></div>}/></div>;
}

function ClusterBrowser({open, onClose, clusters, onSelect}) {
  const [query, setQuery] = useState('');
  if (!open) return null;
  const visible = clusters.filter(c => `${c.name} ${c.id}`.toLowerCase().includes(query.toLowerCase()));
  return <div className="modal-backdrop" onMouseDown={e => e.target === e.currentTarget && onClose()}><div className="modal cluster-browser" role="dialog" aria-modal="true" aria-label="Mission clusters"><div className="modal-header"><div><span className="eyebrow">Mission-wide</span><h2>Cluster browser</h2></div><button className="icon-button" onClick={onClose}><Icon name="close"/></button></div><label className="search-field"><Icon name="search" size={15}/><input autoFocus value={query} onChange={e => setQuery(e.target.value)} placeholder="Search clusters"/></label><div className="browser-grid">{visible.map(c => <button key={c.id} onClick={() => {onSelect(c.id); onClose();}}><span className="browser-image">{c.representative ? <img src={cropUrl(c.representative)}/> : <Icon name="species"/>}</span><span><strong><i>{c.name}</i></strong><small>{c.track_keys?.length || 0} tracks · {c.verification_status === 'verified' ? 'Verified' : 'Needs review'}</small></span><i className="swatch" style={{background:c.color}}/></button>)}</div></div></div>;
}

function TatorExportModal({open, onClose, onToast}) {
  const [preview, setPreview] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportProgress, setExportProgress] = useState(null);
  const [reviewedOnly, setReviewedOnly] = useState(true);
  const [error, setError] = useState('');
  const loadPreview = useCallback(async () => {
    setLoading(true); setError('');
    try {
      const [plan, prior] = await Promise.all([API.post('/api/tator/preview',{reviewed_only:reviewedOnly}),API.get('/api/tator/history')]);
      setPreview(plan); setHistory(prior.exports||[]);
    } catch(e) { setPreview(null); setError(e.message); }
    finally { setLoading(false); }
  }, [reviewedOnly]);
  useEffect(() => { if (open) loadPreview(); }, [open, loadPreview]);
  if (!open) return null;
  const startExport = async () => {
    setExporting(true); setError(''); setExportProgress(null);
    try {
      await API.post('/api/tator/transfer',{reviewed_only:reviewedOnly});
      while (true) {
        await new Promise(resolve=>setTimeout(resolve,1000));
        const next = await API.get('/api/tator/status');
        if (next.progress) setExportProgress(next.progress);
        if (next.status==='running') continue;
        if (next.status==='error') throw new Error(next.error||'Tator export failed.');
        const result = next.result||{};
        setHistory((await API.get('/api/tator/history')).exports||[]);
        onToast({title:result.already_present?'Tator is up to date':'Exported to Tator',text:result.already_present?'The matching immutable version already contains these annotations.':`${result.created_localizations||0} boxes and ${result.created_tracks||0} tracks were created.`});
        setPreview(p=>p?{...p,version:{...p.version,id:result.version_id,action:'reuse'}}:p);
        break;
      }
    } catch(e) { setError(e.message); }
    finally { setExporting(false); setExportProgress(null); }
  };
  // Boxes are most of the upload, so they fill the bar to 90% and tracks the rest.
  const progressShare = p => !p || !p.total ? 0 : p.step==='boxes' ? .9 * p.done / p.total : p.step==='tracks' ? .9 + .1 * p.done / p.total : 0;
  const progressText = p => !p || p.step==='preparing' ? 'Preparing the export…' : `${p.step==='boxes'?'Uploading boxes':'Creating tracks'} · ${p.done.toLocaleString()} of ${p.total.toLocaleString()}`;
  const testConnection = async () => {setLoading(true);setError('');try{await API.post('/api/tator/test',{});await loadPreview();}catch(e){setError(e.message);setLoading(false);}};
  return <div className="modal-backdrop"><div className="modal tator-export-modal" role="dialog" aria-modal="true" aria-label="Export annotations to Tator"><div className="modal-header"><div><span className="eyebrow">External annotation layer</span><h2>Export to Tator</h2></div><button type="button" className="icon-button" disabled={exporting} onClick={onClose}><Icon name="close"/></button></div>{loading?<div className="modal-loading"><span className="loading-orb"/><strong>Checking project, media, and annotation schema…</strong></div>:preview?<div className="tator-export-body"><section className="tator-destination"><div><span>Destination</span><strong>{preview.project_name}</strong><small>{preview.project_id} · {preview.media_count} of {preview.media_total} media matched</small></div><Badge dot tone={preview.ok?'success':'error'}>{preview.ok?'Ready':'Blocked'}</Badge></section><div className="tator-counts"><Metric label="Detections" value={preview.detection_count}/><Metric label="Tracks" value={preview.track_count}/><Metric label="Clusters" value={preview.cluster_count}/><Metric label="Species labels" value={preview.species_count}/></div><label className="tator-filter"><input type="checkbox" checked={reviewedOnly} disabled={exporting} onChange={e=>setReviewedOnly(e.target.checked)}/><span>Only reviewed clusters</span>{preview.skipped_tracks?.not_reviewed>0&&<small>{preview.skipped_tracks.not_reviewed} {preview.skipped_tracks.not_reviewed===1?'track':'tracks'} not reviewed yet{reviewedOnly?' · left out':''}</small>}</label><section><span className="eyebrow">Annotation mapping</span><div className="mapping-table">{preview.mapping.map(row=><div key={row.source}><strong>{row.source}</strong><Icon name="arrow" size={14}/><span><strong>{row.target}</strong><small>{row.detail}</small></span></div>)}</div></section><section className="tator-schema"><div><span>Localization type</span><strong>{preview.localization_type.name}</strong><Badge tone={preview.localization_type.action==='reuse'?'info':'warning'}>{preview.localization_type.action}</Badge></div><div><span>Track state type</span><strong>{preview.track_type.name}</strong><Badge tone={preview.track_type.action==='reuse'?'info':'warning'}>{preview.track_type.action}</Badge></div><div><span>Version</span><strong>{preview.version.name}</strong><Badge tone={preview.version.action==='reuse'?'info':'warning'}>{preview.version.action}</Badge></div></section>{preview.missing_media?.length>0&&<div className="inline-alert pipeline-error"><Icon name="alert" size={16}/><span>{preview.missing_media.length} processed videos do not have a unique Tator media match: {preview.missing_media.slice(0,5).join(', ')}{preview.missing_media.length>5?'…':''}</span></div>}{history.length>0&&<details className="tator-history"><summary>Previous exports ({history.length}) <Icon name="down" size={14}/></summary>{history.slice().reverse().slice(0,5).map((item,index)=><div key={`${item.finished_at}-${index}`}><span><strong>{formatDate(item.finished_at)}</strong><small>Version {item.version_id}</small></span><span>{item.created_localizations||0} boxes · {item.created_tracks||0} tracks</span></div>)}</details>}</div>:<div className="modal-loading error"><Icon name="alert" size={24}/><strong>Export preview unavailable</strong><p>{error||'Tator is not configured.'}</p></div>}{exporting&&<div className="progress-wrap tator-export-progress" role="progressbar" aria-label="Export progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progressShare(exportProgress)*100)}><div className="progress-label"><span>{progressText(exportProgress)}</span><strong>{Math.round(progressShare(exportProgress)*100)}%</strong></div><div className="progress"><i style={{width:`${progressShare(exportProgress)*100}%`}}/></div></div>}{error&&preview&&<div className="inline-alert pipeline-error"><Icon name="alert" size={16}/><span>{error}</span></div>}<div className="modal-footer"><Button variant="secondary" onClick={testConnection} disabled={loading||exporting}>Test connection</Button><div><Button variant="ghost" onClick={onClose} disabled={exporting}>Close</Button><Button variant="primary" icon="upload" onClick={startExport} disabled={!preview?.ok||exporting||loading}>{exporting?'Exporting…':'Export annotations'}</Button></div></div></div></div>;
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
    // Nothing to confirm (no confident suggestion, no name yet): A opens the naming dialog instead of saving the placeholder
    if (action === 'confirm' && !payload.taxonomy && !suggestedName(cluster.suggestion) && !cluster.taxonomy?.scientificName && AUTO_NAME.test(cluster.name || '')) return setCorrecting(true);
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
  const plural = n => `${n} track${n === 1 ? '' : 's'}`;
  // loadTracks selects the first cluster when the tracks reload; this keeps the current one (or the fallback)
  const keepSelection = (next, fallback) => {
    const keep = next?.clusters?.[selectedCluster] ? selectedCluster : fallback;
    if (keep && next?.clusters?.[keep]) localStorage.setItem('natgeo.targetCluster', keep);
  };
  const moveTracks = async (destination, keys = [...selectedTracks]) => {
    if (!keys.length) return onToast({error:'Select one or more crop tracks first.'});
    const moving = keys.filter(key => state?.track_assignments?.[key] !== destination);   // dropped on their own cluster: nothing to do
    if (!moving.length) return;
    try { const next = await API.post('/api/reassign', {track_keys:moving, target_cluster_id:destination}); keepSelection(next, destination); setState(next); setSelectedTracks(new Set()); onToast({text:`${plural(moving.length)} moved to ${clusterMap[destination]?.name || 'the destination cluster'}.`}); }
    catch(e) { onToast({error:e.message}); }
  };
  // A new cluster from the first track, then the rest moved into it (/api/new-cluster takes one track)
  const splitTracks = async keys => {
    if (!keys.length) return;
    try {
      let next = await API.post('/api/new-cluster', {track_key:keys[0]});
      const created = next.track_assignments?.[keys[0]];
      if (keys.length > 1 && created) next = await API.post('/api/reassign', {track_keys:keys.slice(1), target_cluster_id:created});
      if (created) localStorage.setItem('natgeo.targetCluster', created);   // loadTracks selects it once the tracks reload
      setState(next); setSelectedTracks(new Set());
      onToast({text:`${plural(keys.length)} moved to ${next.clusters?.[created]?.name || 'a new cluster'}.`});
    } catch(e) { onToast({error:e.message}); }
  };
  const renameCluster = target => { setSelectedTracks(new Set()); setSelectedCluster(target.id); setCorrecting(true); };
  const approveNext = async () => {
    if (!video) return;
    try { const next = await API.post('/api/approve', {video_name:video}); setState(next); const fresh = await API.get('/api/videos'); setVideos(fresh); const finished = fresh.every(v => v.status === 'approved'); if (next.current_video && !finished) selectVideo(next.current_video); onToast(finished ? {title:'Mission reviewed', text:`All ${fresh.length} video${fresh.length === 1 ? ' is' : 's are'} approved.`} : {title:'Video reviewed', text:'Progress saved. Moving to the next video.'}); }
    catch(e) { onToast({error:e.message}); }
  };
  // Trash with Undo: a whole cluster ("Delete cluster") or the selected crops ("Remove")
  const trashTracks = async (track_keys, title, what) => {
    const refreshSpecies = () => API.get('/api/species').then(onSpeciesRefresh).catch(() => {});
    try {
      const next = await API.post('/api/trash/add', {track_keys}); keepSelection(next); setState(next); setSelectedTracks(new Set()); refreshSpecies();
      onToast({title, text:`${what}: ${plural(track_keys.length)} moved to the trash.`, undo: async () => {
        try { setState(await API.post('/api/trash/restore', {track_keys})); refreshSpecies(); onToast({title:'Restored', text:`${what}: ${plural(track_keys.length)} back where ${track_keys.length === 1 ? 'it was' : 'they were'}.`}); }
        catch(e) { onToast({error:e.message}); }
      }});
    } catch(e) { onToast({error:e.message}); }
  };
  const markNotAnimal = target => trashTracks([...(target.track_keys || [])], 'Cluster deleted', target.name);
  const removeTracks = keys => trashTracks(keys, 'Crops removed', 'Selected crops');
  // The toolbar's main button: approve this video, jump to one still unreviewed, or nothing left to do
  const reviewStep = videos.length && videos.every(v => v.status === 'approved') ? 'done'
    : videos.find(v => v.name === video)?.status === 'approved' ? 'skip' : 'approve';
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
  if (!state?.initialized) return <main className="review-layout init" style={{'--queue-width':queueCollapsed?'50px':`${leftWidth}px`}}><VideoQueue videos={videos} selected={video} onSelect={setVideo} missions={missions} mission={mission} onMission={onMission} state={state} collapsed={queueCollapsed} setCollapsed={setQueueCollapsed}/><InitializeReview videos={videos} loading={loading} onInitialize={async body => {setLoading(true); try {const next=await API.post('/api/initialize',body);setState(next);setVideo(body.seed_video);}catch(e){onToast({error:e.message});}finally{setLoading(false);}}}/></main>;
  return <main className="review-layout" style={{'--queue-width':queueCollapsed?'50px':`${leftWidth}px`,'--class-width':classCollapsed?'50px':`${rightWidth}px`}}>
    <VideoQueue videos={videos} selected={video} onSelect={selectVideo} missions={missions} mission={mission} onMission={onMission} state={state} collapsed={queueCollapsed} setCollapsed={setQueueCollapsed}/>
    {!queueCollapsed && <div className="resize-handle left" onPointerDown={e => startResize('left',e)}/>}
    <section className="review-center">
      <div className="review-toolbar"><div><span className="mono">{video || 'Select a video'}</span>{video && <Badge tone={videos.find(v=>v.name===video)?.status === 'approved' ? 'success' : 'info'}>{pretty(videos.find(v=>v.name===video)?.status)}</Badge>}</div><div><Button variant="secondary" icon="upload" onClick={()=>setTatorOpen(true)}>Export to Tator</Button><button className={`icon-button ${showOverlay?'active':''}`} onClick={() => setShowOverlay(!showOverlay)} title="Toggle detection overlays"><Icon name={showOverlay?'eye':'eyeOff'}/></button><Button variant="ghost" onClick={previous}>Previous</Button>{reviewStep === 'done' ? <Button variant="secondary" icon="check" disabled>Mission reviewed</Button>
        : reviewStep === 'skip' ? <Button variant="primary" onClick={() => selectVideo(videos.find(v => v.status !== 'approved').name)} disabled={loading}>Next unreviewed video</Button>
        : <Button variant="primary" onClick={approveNext} disabled={!video || loading}>Approve video &amp; next</Button>}</div></div>
      <div className="review-scroll">{video ? <><VideoPlayer video={video} showOverlay={showOverlay} clusters={clusterMap} tracks={tracks} seekFrame={seekFrame} speed={speed} onSpeed={setSpeed}/><ClusterStrip clusters={clusters} tracks={tracks} selected={selectedCluster} onSelect={setSelectedCluster} onSeek={frame => {setSeekFrame(null); requestAnimationFrame(()=>setSeekFrame(frame));}} onTrackSelect={key => setSelectedTracks(prev => {const next=new Set(prev);next.has(key)?next.delete(key):next.add(key);return next;})} selectedTracks={selectedTracks} onExpand={() => setBrowser(true)} onNotAnimal={markNotAnimal} onRename={renameCluster} onMoveTracks={moveTracks} onSplitTracks={splitTracks} onRemoveTracks={removeTracks} onClearSelection={() => setSelectedTracks(new Set())}/></> : <EmptyState icon="review" title="Select a video" body="Choose a video from the queue to begin reviewing footage."/>}</div>
    </section>
    {!classCollapsed && <div className="resize-handle right" onPointerDown={e => startResize('right',e)}/>}
    <ClassificationPanel cluster={cluster} tracks={tracks} selectedTracks={selectedTracks} onConfirm={payload => classify('confirm', payload)} onReject={() => setCorrecting(true)} onUncertain={() => classify('uncertain')} collapsed={classCollapsed} setCollapsed={setClassCollapsed}/>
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
    {cluster && <div className="rejected-summary"><span className="modal-crop">{representative ? <img src={cropUrl(representative)}/> : <Icon name="species"/>}</span><div><span>Rejected prediction</span><strong><i>{suggestedName(cluster.suggestion) || cluster.name}</i></strong><small>{suggestedName(cluster.suggestion) && cluster.suggestion.prob != null ? `${Math.round(cluster.suggestion.prob*100)}% model confidence` : 'Confidence not available'}</small></div></div>}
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
  return <div className="detail-drawer"><div className="drawer-header"><div><span className="eyebrow">Taxon record</span><h2><i>{record.name}</i></h2></div><button className="icon-button" onClick={onClose}><Icon name="close"/></button></div><div className="drawer-scroll"><div className="detail-hero">{record.representative ? <img src={cropUrl(record.representative,{deployment:record.representativeDeployment,mission:record.representativeMission})}/> : <span><Icon name="species" size={40}/></span>}</div><div className="detail-badges"><Badge tone={record.verificationStatus==='verified'?'success':'warning'}>{pretty(record.verificationStatus)}</Badge><Badge tone="info">{record.trainingStatus}</Badge></div><section><h3>Taxonomic hierarchy</h3><dl className="detail-list">{['phylum','class','subclass','order','suborder','family','subfamily','genus','species','subspecies','morphospecies'].map(k => t[k] && <div key={k}><dt>{pretty(k)}</dt><dd><i>{t[k]}</i></dd></div>)}</dl>{t.aphiaId && <a className="external-link" href={`https://www.marinespecies.org/aphia.php?p=taxdetails&id=${t.aphiaId}`} target="_blank" rel="noreferrer">WoRMS AphiaID {t.aphiaId} ↗</a>}</section><section><h3>Research record</h3><dl className="detail-list"><div><dt>Confirmed/associated tracks</dt><dd>{record.trackCount}</dd></div><div><dt>Training examples</dt><dd>{record.trainingExamples}</dd></div><div><dt>Expeditions</dt><dd>{record.deployments.join(', ') || 'None'}</dd></div><div><dt>Last updated</dt><dd>{formatDate(record.lastUpdated)}</dd></div></dl></section><section><h3>Labels in clusters</h3>{(() => {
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
  const [view, setView] = useState('grid');
  const [adding, setAdding] = useState(false);
  const ranks = [...new Set(species.map(s => s.taxonomy?.taxonRank).filter(Boolean))].sort();
  const filtered = species.filter(s => {
    const t = s.taxonomy || {};
    const matches = `${s.name} ${t.family||''} ${t.genus||''} ${t.species||''} ${s.deployments.join(' ')}`.toLowerCase().includes(query.toLowerCase());
    return matches && (rank==='all'||t.taxonRank===rank) && (verification==='all'||s.verificationStatus===verification);
  });
  const selected = species.find(s => s.id === openId);
  const saveStandalone = async payload => {
    try { const result = await API.post('/api/species', payload); setSpecies(result.species); setAdding(false); onToast({title:'Taxon added', text:'The record is now available in the Species library.'}); }
    catch(e) { onToast({error:e.message}); }
  };
  if (!species.length) return <main className="page species-page"><div className="page-intro"><div><span className="eyebrow">Scientific taxonomy library</span><h1>Species</h1><p>An expanding record of identified marine taxa and their evidence.</p></div><div className="page-actions"><Button variant="primary" icon="plus" onClick={() => setAdding(true)}>Add Species</Button></div></div>
    <section className="surface library"><EmptyState title="No species yet" body="Names you confirm in Cluster Review appear here."/></section>
    {adding && <TaxonomyModal onClose={()=>setAdding(false)} onSave={saveStandalone}/>}
  </main>;
  return <main className="page species-page"><div className="page-intro"><div><span className="eyebrow">Scientific taxonomy library</span><h1>Species</h1><p>An expanding record of identified marine taxa and their evidence.</p></div><div className="page-actions"><div className="export-menu"><Button variant="secondary" icon="export">Export</Button><div><a href="/api/species/export.csv">CSV</a><a href="/api/species/export.json">JSON</a></div></div><Button variant="primary" icon="plus" onClick={() => setAdding(true)}>Add Species</Button></div></div>
    <div className="library-metrics"><Metric label="Taxa in library" value={species.length}/><Metric label="Human verified" value={species.filter(s=>s.verificationStatus==='verified').length} accent="success"/><Metric label="Awaiting verification" value={species.filter(s=>s.verificationStatus!=='verified').length} accent="warning"/></div>
    <section className="surface library"><div className="library-toolbar"><label className="search-field"><Icon name="search" size={16}/><input value={query} onChange={e=>setQuery(e.target.value)} placeholder="Search scientific name, family, genus, expedition…"/></label><select value={rank} onChange={e=>setRank(e.target.value)}><option value="all">All ranks</option>{ranks.map(r=><option key={r}>{r}</option>)}</select><select value={verification} onChange={e=>setVerification(e.target.value)}><option value="all">All verification</option><option value="verified">Verified</option><option value="awaiting_verification">Awaiting verification</option></select><div className="view-toggle"><button className={view==='grid'?'active':''} onClick={()=>setView('grid')} aria-label="Grid view"><Icon name="grid" size={16}/></button><button className={view==='table'?'active':''} onClick={()=>setView('table')} aria-label="List view"><Icon name="list" size={16}/></button></div></div>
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

const RECENT_VERSIONS = 5;   // the Training timeline shows the newest versions; older ones on request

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
  const [openVersions, setOpenVersions] = useState(() => new Set());   // versions whose changes are shown
  const [allVersions, setAllVersions] = useState(false);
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
  const switchToOriginal = async () => {
    if (!window.confirm('Switch back to the original model (v1)? Your labels are kept, and the next label change trains a new version from all of them.')) return;
    try { await API.post('/api/classifier/reset', {}); onToast({title: 'Using the original model', text: 'v1 is the current model again.'}); await after(); }
    catch (e) { onToast({error: e.message}); }
  };
  const toggleVersion = id => setOpenVersions(previous => { const next = new Set(previous); next.has(id) ? next.delete(id) : next.add(id); return next; });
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
      {(allVersions ? timeline.versions : timeline.versions.slice(0, RECENT_VERSIONS)).map(g => {
        const changes = g.items.length, open = openVersions.has(g.id);
        return <div key={g.id} className="tl-group">
          <div className="tl-head"><button className="tl-toggle" onClick={() => toggleVersion(g.id)} disabled={!changes} aria-expanded={changes ? open : undefined}>
            <strong>v{g.version}</strong>{g.version === timeline.current && <Badge tone="success">Current</Badge>}
            <span>{formatDateTime(g.at)} · {g.version === 1 ? 'back to the original model' : changes ? `${changes} change${changes === 1 ? '' : 's'}` : 'no changes'}</span>
            {changes > 0 && <Icon name="chevron" size={13}/>}</button>
            {g.new_classes?.length > 0 && <Badge tone="info">new: {g.new_classes.join(', ')}</Badge>}
            {g.revertable && g.version > 1 && <Button variant="ghost" className="tl-revert" onClick={() => revert(g)}>Revert v{g.version}</Button>}</div>
          {open && g.items.map(i => <TimelineItem key={i.id} item={i} onUndo={undo}/>)}
        </div>;
      })}
      {timeline.versions.length > RECENT_VERSIONS && <button className="text-button tl-more" onClick={() => setAllVersions(v => !v)}>{allVersions ? 'Show fewer versions' : `Show ${timeline.versions.length - RECENT_VERSIONS} older version${timeline.versions.length - RECENT_VERSIONS === 1 ? '' : 's'}`}</button>}
      <div className="tl-group original"><div className="tl-head"><strong>v1</strong>{timeline.current === 1 && <Badge tone="success">Current</Badge>}<span>{timeline.original.summary}</span>
        {timeline.current !== 1 && <Button variant="ghost" className="tl-revert" onClick={switchToOriginal}>Use the original model</Button>}</div></div>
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

// Settings: the model (training history), connection status and the clustering reset.
// `model` is the TrainingPage element, built in App with the props it has always had.
function SettingsPage({model, connections, mission, onRetrain, onReset}) {
  const sections = [['model', 'Model'], ['connections', 'Connections'], ['reset', 'Reset clustering']];
  const refs = useRef({});
  const [active, setActive] = useState('model');
  const show = id => { setActive(id); refs.current[id]?.scrollIntoView({behavior: 'smooth', block: 'start'}); };
  return <div className="page settings-page">
    <div className="page-intro"><div><h1>Settings</h1></div></div>
    <div className="settings-layout">
      <nav className="settings-nav" aria-label="Settings sections">{sections.map(([id, label]) => <button key={id} className={active === id ? 'active' : ''} onClick={() => show(id)}>{label}</button>)}</nav>
      <div className="settings-content">
        <section ref={el => { refs.current.model = el; }} className="settings-section settings-model">
          <div className="section-heading"><h2>Model</h2><Button variant="secondary" onClick={onRetrain}>Retrain now</Button></div>
          {model}
        </section>
        <section ref={el => { refs.current.connections = el; }} className="settings-section">
          <div className="section-heading"><h2>Connections</h2></div>
          <div className="surface connections-table-wrap"><table className="connections-table">
            <thead><tr><th>Service</th><th>Status</th><th>Needed for</th></tr></thead>
            <tbody>{CONNECTION_IDS.map(id => {
              const item = connections?.[id] || {};
              return <tr key={id}><td>{item.label || pretty(id)}</td><td><span className={`connection-status ${connectionTone(item.status)}`}><i/>{pretty(item.status || 'unknown')}</span></td><td>{CONNECTION_NEEDS[id]}</td></tr>;
            })}</tbody>
          </table></div>
        </section>
        <section ref={el => { refs.current.reset = el; }} className="settings-section">
          <div className="section-heading"><h2>Reset clustering</h2></div>
          <Button variant="danger" onClick={onReset}>{mission ? `Reset clustering for ${mission}` : 'Reset clustering'}</Button>
        </section>
      </div>
    </div>
  </div>;
}

function App() {
  const [view, setView] = useState(() => {
    const saved = localStorage.getItem('natgeo.view');
    if (saved === 'training') return 'settings';   // Training now lives in Settings
    return ['home', 'pipeline', 'review', 'species', 'settings'].includes(saved) ? saved : 'home';
  });
  const [state, setState] = useState(null);
  const [videos, setVideos] = useState([]);
  const [deployments, setDeployments] = useState([]);
  const [deployment, setDeployment] = useState('');
  const [missions, setMissions] = useState([]);
  const [mission, setMission] = useState('');
  const [species, setSpecies] = useState([]);
  const [classifier, setClassifier] = useState(null);
  const [pipeline, setPipeline] = useState(null);
  const [connections, setConnections] = useState(null);
  const [toast, setToast] = useState(null);
  const [help, setHelp] = useState(false);
  const [footageMode, setFootageMode] = useState(null);   // null (closed) or 'existing'
  const [footageMission, setFootageMission] = useState(''); // Mission ID the dialog opens with
  const [speciesOpenId, setSpeciesOpenId] = useState(null);
  const [trainingQuery, setTrainingQuery] = useState('');
  const [trainingReload, setTrainingReload] = useState(0);
  const [loading, setLoading] = useState(true);
  const [fatal, setFatal] = useState('');

  useEffect(() => { localStorage.setItem('natgeo.view', view); }, [view]);
  const refreshCore = useCallback(async (opened = false) => {
    const [nextState, nextVideos, nextDeps, nextMissions, nextSpecies, nextClassifier, nextPipeline, nextConnections] = await Promise.all([
      API.get('/api/state'), API.get('/api/videos'), API.get('/api/deployments'), API.get('/api/review/missions'),
      API.get('/api/species'), API.get('/api/classifier/status'), API.get('/api/pipeline/status'), API.get('/api/connections/status'),
    ]);
    // The server starts with no expedition selected when it had none, and a run that creates the first one
    // doesn't select it: select the one shown here, or Open looks for its missions in no expedition at all
    if (nextDeps.length && !nextDeps.some(d => d.is_current)) {
      await API.post('/api/select-deployment', {deployment_id: nextDeps[0].deployment_id});
      return refreshCore(opened);
    }
    // The server opens a mission only at startup or on a switch, so after the first mission of an
    // expedition finishes it has none open: open the first one with results, so Review shows its videos
    if (!opened && nextMissions.length && !nextMissions.some(m => m.is_current)) {
      for (const m of nextMissions) {
        try { await API.post('/api/select-review-mission', {mission_id: m.mission_id}); return refreshCore(true); }
        catch (_) {}   // no results yet (still processing): try the next one
      }
    }
    setState(nextState); setVideos(nextVideos); setDeployments(nextDeps); setMissions(nextMissions);
    setSpecies(nextSpecies.species || []); setClassifier(nextClassifier); setPipeline(nextPipeline);
    setConnections(nextConnections);
    setDeployment(nextDeps.find(d=>d.is_current)?.deployment_id || nextDeps[0]?.deployment_id || '');
    setMission(nextMissions.find(m=>m.is_current)?.mission_id || nextMissions[0]?.mission_id || '');
  }, []);
  useEffect(() => { refreshCore().catch(e => setFatal(e.message)).finally(()=>setLoading(false)); }, []);
  useEffect(() => {
    const id = setInterval(async () => {try {const [p,c]=await Promise.all([API.get('/api/pipeline/status'),API.get('/api/classifier/status')]);setPipeline(p);setClassifier(c);}catch(_){}}, 3500);
    return () => clearInterval(id);
  }, []);
  const completedRef = useRef(false);
  useEffect(() => {   // when a run reaches 'done', reload once (moved from PipelinePage)
    if (pipeline?.current_stage === 'done' && !completedRef.current) {
      completedRef.current = true;
      refreshCore().catch(()=>{});
    }
    if (pipeline?.running) completedRef.current = false;
  }, [pipeline?.running, pipeline?.current_stage]);
  const switchDeployment = async id => {
    if (!id || id===deployment) return;
    try { const result=await API.post('/api/select-deployment',{deployment_id:id}); setDeployment(id); setMission(result.mission_id||''); await refreshCore(); }
    catch(e){setToast({error:e.message});}
  };
  const switchMission = async id => {
    if (!id || id===mission) return false;
    try {await API.post('/api/select-review-mission',{mission_id:id});setMission(id);const [s,v,sp]=await Promise.all([API.get('/api/state'),API.get('/api/videos'),API.get('/api/species')]);setState(s);setVideos(v);setSpecies(sp.species||[]);return true;}catch(e){setToast({error:e.message});return false;}
  };
  const openMission = async id => { if (await switchMission(id)) setView('review'); };
  const openFootage = (mode, missionId = '') => { setFootageMission(missionId); setFootageMode(mode); };
  const retrain = async () => {try{const result=await API.post('/api/classifier/retrain',{});setClassifier(result);setToast({title:'Training queued',text:result.message||'Verified feedback will be evaluated in the next model version.'});}catch(e){setToast({error:e.message});}};
  const reset = async () => {if(!window.confirm('Restart clustering for this mission? This action cannot be undone.'))return;try{const next=await API.post('/api/reset',{});setState(next);setToast({title:'Clustering restarted',text:'The mission is ready to initialize again.'});}catch(e){setToast({error:e.message});}};
  const openTraining = query => {setTrainingQuery(typeof query === 'string' ? query : '');setSpeciesOpenId(null);setView('settings');};   // Settings opens at its first section, Model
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
  const footageStarted = async plan => {
    setFootageMode(null);
    setToast({title:'Detection started', text:`${plan.queued_count} video${plan.queued_count===1?'':'s'} queued for ${plan.mission_id}${plan.skipped_count?`; ${plan.skipped_count} already done and skipped`:''}.`});
    await refreshCore().catch(()=>{});
  };
  const reviewObservation = async observation => {try{if(observation.deployment!==deployment)await API.post('/api/select-deployment',{deployment_id:observation.deployment});await API.post('/api/select-review-mission',{mission_id:observation.mission});localStorage.setItem('natgeo.targetVideo',observation.video);setSpeciesOpenId(null);await refreshCore();setView('review');}catch(e){setToast({error:e.message});}};
  if (loading) return <div className="app-loading"><span className="natgeo-mark"/><strong>Loading research workspace</strong><i/></div>;
  if (fatal) return <div className="app-error"><Icon name="alert" size={28}/><h1>Workspace unavailable</h1><p>{fatal}</p><Button variant="primary" onClick={()=>location.reload()}>Try again</Button></div>;
  return <div className="app-shell">
   <TopNav view={view} setView={setView} deployments={deployments} currentDeployment={deployment} onDeploymentChange={switchDeployment} openSettings={()=>setView('settings')} openHelp={()=>setHelp(true)} pipeline={pipeline}/>
    {view==='home' && <HomePage deployment={deployment} mission={mission} videos={videos} pipeline={pipeline} onAddFootage={missionId=>openFootage('existing', missionId)} onViewProgress={()=>setView('pipeline')} onReview={()=>setView('review')} onOpenMission={openMission}/>}
    {view==='pipeline' && <PipelinePage pipeline={pipeline} setPipeline={setPipeline} onReviewResults={reviewPipelineResults} onAddFootage={()=>openFootage('existing')} onBack={()=>setView('home')}/>}
    {view==='review' && <ReviewPage key={`${deployment}-${mission}`} state={state} setState={setState} videos={videos} setVideos={setVideos} mission={mission} missions={missions} onMission={switchMission} onToast={setToast} onSpeciesRefresh={setSpecies}/>}
    {view==='species' && <SpeciesPage species={species} setSpecies={setSpecies} onToast={setToast} openId={speciesOpenId} setOpenId={setSpeciesOpenId} onReview={reviewObservation} onTraining={openTraining}/>}
    {view==='settings' && <SettingsPage connections={connections} mission={mission} onRetrain={retrain} onReset={reset}
      model={<TrainingPage classifier={classifier} reloadKey={trainingReload} query={trainingQuery} setQuery={setTrainingQuery} onToast={setToast} onUndo={undo} onGoTo={goToCluster} onChanged={() => refreshCore().catch(() => {})}/>}/>}
    <Toast toast={toast} onClose={()=>setToast(null)} onUndo={async id => {setToast(null); await undo(id);}}/><HelpDialog open={help} onClose={()=>setHelp(false)}/>
    {footageMode && <AddFootageDialog deployments={deployments} currentDeployment={deployment} currentMission={footageMission} pipeline={pipeline} onClose={()=>setFootageMode(null)} onStarted={footageStarted}/>}
  </div>;
}

ReactDOM.createRoot(document.getElementById('root')).render(<App/>);
