import Icon from './Icon.jsx';

const STAGE_LABELS = {
  semantic: 'Semantic branch (EfficientNet-B0)',
  temporal: 'Temporal branch (ResNet-18 + LSTM)',
  fusion: 'Fusion, Mahalanobis + RBF-SVM',
};

export default function PipelineStatus({ status, loading, onRetry }) {
  const stages = status?.stages || {};
  const ready = !!status?.ready;
  const unreachable = !loading && !status?.stages;

  const badge = loading
    ? { cls: '', text: 'Checking…' }
    : ready
      ? { cls: 'badge-real', text: 'Ready' }
      : { cls: 'badge-warn', text: unreachable ? 'Unreachable' : 'Unavailable' };

  return (
    <section className="panel" aria-labelledby="status-h">
      <div className="panel-head">
        <h3 id="status-h">Service status</h3>
        <span className={`badge ${badge.cls}`} role="status">
          <span className="dot" />
          {badge.text}
        </span>
      </div>
      <div className="panel-body">
        {!unreachable && (
          <ul className="status-list">
            {Object.entries(STAGE_LABELS).map(([key, label]) => (
              <li key={key}>
                <span className={`status-dot ${loading ? '' : stages[key] ? 'ok' : 'bad'}`} />
                {label}
              </li>
            ))}
          </ul>
        )}
        <p className="muted" style={{ fontSize: 13.5, marginTop: unreachable ? 0 : 14 }}>
          {loading
            ? 'Contacting the inference service…'
            : status?.message ||
              (ready
                ? 'All model artifacts are loaded. Analysis is available.'
                : 'Required model artifacts were not found by the server.')}
        </p>
        {!loading && !ready && onRetry && (
          <button type="button" className="btn btn-secondary" style={{ marginTop: 14, height: 34 }} onClick={onRetry}>
            <Icon name="refresh" /> Check again
          </button>
        )}
      </div>
    </section>
  );
}
