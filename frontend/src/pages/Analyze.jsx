import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { getStatus, getMetrics, predict } from '../api.js';
import PipelineStatus from '../components/PipelineStatus.jsx';
import MetricsPanel from '../components/MetricsPanel.jsx';
import Dropzone from '../components/Dropzone.jsx';
import ResultCard from '../components/ResultCard.jsx';

const ALLOWED_EXTS = ['.mp4', '.avi', '.mov', '.mkv'];
const MAX_BYTES = 200 * 1024 * 1024;

export default function Analyze() {
  const [status, setStatus] = useState(null);
  const [statusLoading, setStatusLoading] = useState(true);
  const [metrics, setMetrics] = useState(null);
  const [metricsLoading, setMetricsLoading] = useState(true);
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  useEffect(() => {
    getStatus()
      .then(setStatus)
      .catch(() => setStatus({ ready: false, stages: {}, message: 'Could not reach the backend /status endpoint.' }))
      .finally(() => setStatusLoading(false));

    getMetrics()
      .then(setMetrics)
      .catch(() => setMetrics({ ready: false, report: null, message: 'Could not reach the backend /metrics endpoint.' }))
      .finally(() => setMetricsLoading(false));
  }, []);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function onFile(f) {
    if (!f) return;
    const dotIdx = f.name.lastIndexOf('.');
    const ext = dotIdx >= 0 ? f.name.slice(dotIdx).toLowerCase() : '';
    if (!ALLOWED_EXTS.includes(ext)) {
      setFile(null);
      setResult(null);
      setError(`Unsupported file format "${ext || 'unknown'}". Allowed formats: ${ALLOWED_EXTS.join(', ')}.`);
      return;
    }
    if (f.size > MAX_BYTES) {
      setFile(null);
      setResult(null);
      setError('Selected file exceeds the 200 MB upload limit.');
      return;
    }
    setFile(f);
    setResult(null);
    setError(null);
  }

  async function onAnalyze() {
    if (!file || !status?.ready) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const data = await predict(file);
      setResult(data);
    } catch (err) {
      setError(err.message || 'Inference failed.');
    } finally {
      setBusy(false);
    }
  }

  const ready = !!status?.ready;

  return (
    <div className="page" style={{ paddingTop: 56 }}>
      <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.4 }}>
        <div className="section-title">Analyze</div>
        <h1 style={{ margin: '0 0 8px', fontSize: '2rem' }}>Upload a video</h1>
        <p style={{ color: 'var(--text-dim)', margin: '0 0 32px', maxWidth: 600 }}>
          Runs the full research pipeline: frame sampling → MTCNN face detection → semantic (256-D) +
          temporal (256-D) + handcrafted forensic (63-D) feature extraction → Ledoit-Wolf Mahalanobis
          distance (+1-D) → 576-D RBF-SVM classification.
        </p>

        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.4fr) minmax(0, 1fr)', gap: 24 }}>
          <div className="glass" style={{ padding: 24 }}>
            <Dropzone file={file} onFile={onFile} />

            {previewUrl && (
              <div style={{ marginTop: 16 }}>
                <div style={{ fontSize: '0.8rem', color: 'var(--text-dimmer)', marginBottom: 6 }}>
                  Uploaded clip preview
                </div>
                <video
                  src={previewUrl}
                  controls
                  style={{
                    width: '100%',
                    maxHeight: 240,
                    borderRadius: 10,
                    background: '#05050a',
                    border: '1px solid var(--border)',
                  }}
                />
              </div>
            )}

            <div style={{ display: 'flex', alignItems: 'center', gap: 16, marginTop: 20, flexWrap: 'wrap' }}>
              <button className="btn" disabled={!file || busy || !ready} onClick={onAnalyze}>
                {busy ? 'Running pipeline…' : 'Analyze video'}
              </button>

              {!statusLoading && !ready && (
                <span style={{ fontSize: '0.85rem', color: 'var(--pending)' }}>
                  Inference unavailable — required model checkpoints/artifacts are missing.
                </span>
              )}
            </div>

            {busy && (
              <p style={{ marginTop: 14, color: 'var(--text-dim)', fontSize: '0.9rem' }}>
                Extracting semantic, temporal, and forensic signals and scoring with RBF-SVM…
              </p>
            )}
            {error && (
              <p style={{ marginTop: 14, color: 'var(--fake)', fontSize: '0.9rem' }}>Error: {error}</p>
            )}

            <ResultCard result={result} />
          </div>

          <div>
            <PipelineStatus status={status} loading={statusLoading} />
            <MetricsPanel metrics={metrics} loading={metricsLoading} />
          </div>
        </div>
      </motion.div>
    </div>
  );
}
