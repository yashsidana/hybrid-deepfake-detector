import { motion } from 'framer-motion';

const STAGES = [
  { n: 1, title: 'Dataset Collection', detail: 'Standardized adapters for Celeb-DF v2, DFD, and extensible benchmarks' },
  { n: 2, title: 'Semantic Feature Extraction', detail: 'EfficientNet-B0 over representative face crop → 256-D embedding' },
  { n: 3, title: 'Temporal & Forensic Signals', detail: 'ResNet-18 + 1-layer LSTM (256-D) + handcrafted forensic vector (63-D)' },
  { n: 4, title: 'Feature Fusion', detail: 'Concatenate modalities → 575-D base representation' },
  { n: 5, title: 'Distribution Matching', detail: 'Ledoit-Wolf Mahalanobis distance from genuine baseline (+1-D → 576-D)' },
  { n: 6, title: 'Scaling & Classification', detail: 'StandardScaler + balanced RBF-SVM trained on fused features' },
  { n: 7, title: 'Evaluation & Ablation', detail: 'ROC-AUC, Macro-F1, Balanced Accuracy, EER, cross-dataset validation' },
  { n: 8, title: 'Web-Based Detection Interface', detail: 'FastAPI + React inference app with per-branch diagnostics' },
];

const BRANCHES = [
  {
    name: 'Semantic branch',
    color: 'var(--accent-2)',
    detail: 'EfficientNet-B0 over a single face crop → 256-D embedding capturing spatial synthesis artifacts.',
  },
  {
    name: 'Temporal branch',
    color: 'var(--accent)',
    detail: 'ResNet-18 + 1-layer unidirectional LSTM over a 16-frame RGB face sequence → 256-D temporal embedding.',
  },
  {
    name: 'Forensic branch',
    color: 'var(--accent-3)',
    detail: '24-D SRM residuals + 21-D LBP/texture + 12-D landmark motion + 4-D rPPG + 2 validity flags → 63-D vector.',
  },
];

export default function Architecture() {
  return (
    <div className="page" style={{ paddingTop: 56 }}>
      <div className="section-title">Architecture</div>
      <h1 style={{ margin: '0 0 8px', fontSize: '2rem' }}>How the pipeline works</h1>
      <p style={{ color: 'var(--text-dim)', margin: '0 0 40px', maxWidth: 640 }}>
        Eight stages, end to end — three feature-extraction branches run independently (256 + 256 + 63 = 575-D),
        augmented by Ledoit-Wolf Mahalanobis distribution distance (+1-D = 576-D), then classified by a saved RBF-SVM.
      </p>

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
          gap: 14,
          marginBottom: 56,
        }}
      >
        {STAGES.map((s, i) => (
          <motion.div
            key={s.n}
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: '-40px' }}
            transition={{ duration: 0.4, delay: (i % 4) * 0.06 }}
            whileHover={{ y: -4, borderColor: 'rgba(124,92,255,0.5)' }}
            className="glass"
            style={{ padding: '18px 20px', position: 'relative' }}
          >
            <div
              style={{
                width: 26,
                height: 26,
                borderRadius: 8,
                background: 'linear-gradient(135deg, var(--accent), var(--accent-2))',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: '0.8rem',
                fontWeight: 700,
                color: '#08040f',
                marginBottom: 12,
              }}
            >
              {s.n}
            </div>
            <div style={{ fontWeight: 600, marginBottom: 4, fontSize: '0.95rem' }}>{s.title}</div>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-dimmer)', lineHeight: 1.4 }}>{s.detail}</div>
          </motion.div>
        ))}
      </div>

      <h2 style={{ fontSize: '1.3rem', margin: '0 0 20px' }}>The three feature branches</h2>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 16 }}>
        {BRANCHES.map((b, i) => (
          <motion.div
            key={b.name}
            initial={{ opacity: 0, scale: 0.95 }}
            whileInView={{ opacity: 1, scale: 1 }}
            viewport={{ once: true }}
            transition={{ duration: 0.4, delay: i * 0.1 }}
            className="glass"
            style={{ padding: 22, borderTop: `3px solid ${b.color}` }}
          >
            <div style={{ fontWeight: 700, marginBottom: 8 }}>{b.name}</div>
            <div style={{ fontSize: '0.87rem', color: 'var(--text-dim)', lineHeight: 1.5 }}>{b.detail}</div>
          </motion.div>
        ))}
      </div>
    </div>
  );
}
