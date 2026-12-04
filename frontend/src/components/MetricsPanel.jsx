const METRIC_LABELS = [
  ['accuracy', 'Accuracy'],
  ['precision', 'Precision (fake)'],
  ['recall', 'Recall (fake)'],
  ['f1_score', 'F1 (fake)'],
  ['macro_f1', 'Macro F1'],
  ['balanced_accuracy', 'Balanced accuracy'],
  ['roc_auc', 'ROC-AUC'],
];

const pct = (v) => (typeof v === 'number' ? `${Math.round(v * 1000) / 10}%` : '—');

/** Renders the saved held-out evaluation report exactly as served by GET /metrics. */
export default function MetricsPanel({ metrics, loading }) {
  if (loading) return <p className="muted">Loading evaluation report…</p>;

  if (!metrics?.ready || !metrics.report) {
    return (
      <div className="callout info">
        <p>{metrics?.message || 'The saved evaluation report is not available from the server right now.'}</p>
      </div>
    );
  }

  const r = metrics.report;
  const cm = Array.isArray(r.confusion_matrix) ? r.confusion_matrix : null;

  return (
    <div className="stack-lg">
      <div className="metrics">
        {METRIC_LABELS.filter(([k]) => typeof r[k] === 'number').map(([k, label]) => (
          <div className="metric" key={k}>
            <b>{pct(r[k])}</b>
            <span>{label}</span>
          </div>
        ))}
      </div>

      {cm && (
        <div style={{ overflowX: 'auto' }}>
          <table className="cm">
            <caption className="sr-only">Confusion matrix on the held-out test set</caption>
            <thead>
              <tr>
                <th scope="col" />
                <th scope="col">Predicted real</th>
                <th scope="col">Predicted fake</th>
              </tr>
            </thead>
            <tbody>
              {cm.map((row, i) => (
                <tr key={i}>
                  <th scope="row">{i === 0 ? 'Actual real' : 'Actual fake'}</th>
                  {row.map((v, j) => (
                    <td key={j} className={i === j ? 'good' : 'bad'}>{v}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {r.num_real_test != null && r.num_fake_test != null && (
        <p className="muted" style={{ fontSize: 14 }}>
          Held-out test set: {r.num_real_test} real and {r.num_fake_test} fake clips. The classes are heavily
          imbalanced, so read accuracy alongside balanced accuracy and per-class results.
        </p>
      )}
    </div>
  );
}
