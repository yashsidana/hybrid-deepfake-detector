import { useCallback, useEffect, useRef, useState } from 'react';
import { getStatus, predict } from '../api.js';
import Dropzone from '../components/Dropzone.jsx';
import ResultCard from '../components/ResultCard.jsx';
import PipelineStatus from '../components/PipelineStatus.jsx';
import { MetricsSummaryCard } from '../components/MetricsPanel.jsx';
import Icon from '../components/Icon.jsx';

const ALLOWED_EXTS = ['.mp4', '.avi', '.mov', '.mkv'];
const MAX_BYTES = 200 * 1024 * 1024;

const fmtSize = (b) => (b >= 1024 * 1024 ? `${(b / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`);
const fmtDur = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

function describeError(err) {
  if (err?.name === 'TypeError') {
    return {
      title: 'Could not reach the server',
      body: 'The analysis service did not respond. If it was idle it may still be starting up. Wait a moment and try again.',
    };
  }
  const detail = err?.message;
  switch (err?.status) {
    case 400: return { title: 'This file could not be analyzed', body: detail };
    case 413: return { title: 'File too large', body: detail || 'The file exceeds the 200 MB limit.' };
    case 502:
    case 504:
      return { title: 'The request timed out', body: 'The server took too long to respond. Try a shorter clip, or try again shortly.' };
    case 503: return { title: 'Model is not ready', body: detail || 'One or more checkpoints are missing on the server.' };
    default: return { title: 'Analysis failed', body: detail || 'An unexpected error occurred while analyzing the video.' };
  }
}

export default function Analyze() {
  const [status, setStatus] = useState(null);
  const [statusLoading, setStatusLoading] = useState(true);
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [duration, setDuration] = useState(null);
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const submitting = useRef(false);
  const resultRef = useRef(null);

  const loadStatus = useCallback(() => {
    setStatusLoading(true);
    getStatus()
      .then((s) => setStatus(s))
      .catch(() => setStatus({ ready: false, message: 'Could not reach the backend service.' }))
      .finally(() => setStatusLoading(false));
  }, []);

  useEffect(loadStatus, [loadStatus]);

  useEffect(() => {
    if (!file) { setPreviewUrl(null); setDuration(null); return; }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    if (!busy) return;
    const start = Date.now();
    setElapsed(0);
    const id = setInterval(() => setElapsed(Math.floor((Date.now() - start) / 1000)), 1000);
    return () => clearInterval(id);
  }, [busy]);

  useEffect(() => {
    if (result) resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, [result]);

  function onFile(f) {
    if (!f || busy) return;
    const dot = f.name.lastIndexOf('.');
    const ext = dot >= 0 ? f.name.slice(dot).toLowerCase() : '';
    setResult(null);
    if (!ALLOWED_EXTS.includes(ext)) {
      setFile(null);
      setError({ title: 'Unsupported file format', body: `“${ext || 'unknown'}” is not supported. Please choose an MP4, AVI, MOV or MKV video.` });
      return;
    }
    if (f.size > MAX_BYTES) {
      setFile(null);
      setError({ title: 'File too large', body: `This file is ${fmtSize(f.size)}. The upload limit is 200 MB.` });
      return;
    }
    if (f.size === 0) {
      setFile(null);
      setError({ title: 'Empty file', body: 'The selected file contains no data.' });
      return;
    }
    setFile(f);
    setError(null);
  }

  function reset() {
    setFile(null);
    setResult(null);
    setError(null);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  async function onAnalyze() {
    if (!file || submitting.current) return;
    if (status && !status.ready) {
      setError({ title: 'Model is not ready', body: status.message || 'Checkpoints are not loaded on the server.' });
      return;
    }
    submitting.current = true;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const data = await predict(file);
      setResult(data);
    } catch (err) {
      setError(describeError(err));
    } finally {
      submitting.current = false;
      setBusy(false);
    }
  }

  const canAnalyze = !!file && !busy && (statusLoading || status?.ready !== false);

  return (
    <>
      <section className="page-head">
        <div className="container">
          <div className="inner">
            <span className="eyebrow">Detect Media</span>
            <h1>Analyze a video</h1>
            <p className="lead">
              Upload a clip to check it for signs of manipulation or AI generation. The backend runs all three
              branches and returns a fused verdict with per-branch probabilities and forensic cues.
            </p>
          </div>
        </div>
      </section>

      <section className="section-tight">
        <div className="container tool-grid">
          <div>
            <div className="panel">
              <div className="panel-head">
                <h2>{file ? 'Selected video' : 'Upload video'}</h2>
                <span className="badge">Video only</span>
              </div>
              <div className="panel-body">
                {!file ? (
                  <Dropzone onFile={onFile} disabled={busy} maxMb={200} />
                ) : (
                  <>
                    <div className="file-row">
                      <span className="icon-box"><Icon name="film" /></span>
                      <div className="file-info">
                        <div className="file-name" title={file.name}>{file.name}</div>
                        <div className="file-meta">
                          <span>{fmtSize(file.size)}</span>
                          <span>{file.name.split('.').pop().toUpperCase()}</span>
                          {duration != null && <span>{fmtDur(duration)}</span>}
                        </div>
                      </div>
                      <div className="file-actions">
                        <label className="btn btn-secondary" aria-disabled={busy} style={{ cursor: busy ? 'not-allowed' : 'pointer' }}>
                          Replace
                          <input
                            type="file"
                            accept={ALLOWED_EXTS.join(',')}
                            hidden
                            disabled={busy}
                            onChange={(e) => { onFile(e.target.files[0]); e.target.value = ''; }}
                          />
                        </label>
                        <button type="button" className="btn btn-ghost" onClick={reset} disabled={busy} aria-label="Remove file">
                          <Icon name="x" /> Remove
                        </button>
                      </div>
                    </div>

                    {previewUrl && (
                      <div className="preview">
                        <video
                          src={previewUrl}
                          controls
                          preload="metadata"
                          aria-label="Preview of selected video"
                          onLoadedMetadata={(e) => Number.isFinite(e.target.duration) && setDuration(e.target.duration)}
                        />
                      </div>
                    )}
                  </>
                )}

                {error && (
                  <div className="alert alert-error" role="alert">
                    <Icon name="alert" />
                    <div>
                      <b>{error.title}</b>
                      {error.body}
                      {file && !busy && (
                        <div>
                          <button type="button" className="btn btn-secondary" onClick={() => { loadStatus(); onAnalyze(); }}>
                            <Icon name="refresh" /> Try again
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {busy && (
                  <div className="processing" role="status">
                    <div className="processing-head">
                      <span className="spinner dark" />
                      Analyzing video
                      <span className="elapsed">{fmtDur(elapsed)}</span>
                    </div>
                    <div className="indeterminate" />
                    <ul>
                      <li>Sampling frames and locating faces with MTCNN</li>
                      <li>Extracting semantic (256-D), temporal (256-D) and forensic (63-D) features</li>
                      <li>Computing Mahalanobis distance and scoring with the fused RBF-SVM</li>
                    </ul>
                    <p className="muted" style={{ fontSize: 13, marginTop: 12 }}>
                      Longer clips take longer. Keep this tab open until the result appears.
                    </p>
                  </div>
                )}

                <div className="action-row">
                  <button type="button" className="btn btn-primary btn-lg" disabled={!canAnalyze} onClick={onAnalyze}>
                    {busy ? (<><span className="spinner" /> Analyzing…</>) : (<>Analyze Media <Icon name="arrow" /></>)}
                  </button>
                  {!file && !busy && <span className="hint">Select a video to begin.</span>}
                </div>
              </div>
            </div>
          </div>

          <aside className="side" aria-label="Tool information">
            <PipelineStatus status={status} loading={statusLoading} onRetry={loadStatus} />

            <MetricsSummaryCard />

            <section className="panel" aria-labelledby="req-h">
              <div className="panel-head"><h3 id="req-h">Requirements</h3></div>
              <div className="panel-body">
                <dl className="kv">
                  <div><dt>Formats</dt><dd>MP4 · AVI · MOV · MKV</dd></div>
                  <div><dt>Max size</dt><dd>200 MB</dd></div>
                  <div><dt>Media type</dt><dd>Video</dd></div>
                  <div><dt>Best results</dt><dd>Visible face</dd></div>
                </dl>
              </div>
            </section>

            <section className="panel" aria-labelledby="read-h">
              <div className="panel-head"><h3 id="read-h">Reading the result</h3></div>
              <div className="panel-body">
                <ul className="legend">
                  <li><span className="badge badge-real"><span className="dot" />Real</span>Signals are consistent with authentic footage.</li>
                  <li><span className="badge badge-warn"><span className="dot" />Uncertain</span>The model is near its decision boundary. Review manually.</li>
                  <li><span className="badge badge-fake"><span className="dot" />Fake</span>Signals suggest manipulation or AI generation.</li>
                </ul>
              </div>
            </section>
          </aside>
        </div>

        <div className="container" ref={resultRef}>
          <ResultCard result={result} file={file} previewUrl={previewUrl} onReset={reset} />
        </div>
      </section>
    </>
  );
}
