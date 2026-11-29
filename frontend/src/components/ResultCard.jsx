import { motion, AnimatePresence } from 'framer-motion';

export default function ResultCard({ result }) {
  if (!result) return null;

  const cls = (result.classification || result.prediction || 'real').toUpperCase();
  const isFake = cls === 'FAKE';
  const isUncertain = cls === 'UNCERTAIN';
  const accentColor = isFake ? 'var(--fake)' : isUncertain ? 'var(--pending)' : 'var(--real)';
  const borderBg = isFake
    ? 'rgba(251,113,133,0.4)'
    : isUncertain
      ? 'rgba(251,191,36,0.45)'
      : 'rgba(52,211,153,0.4)';
  const cardBg = isFake
    ? 'linear-gradient(180deg, rgba(251,113,133,0.08), var(--bg-elev))'
    : isUncertain
      ? 'linear-gradient(180deg, rgba(251,191,36,0.08), var(--bg-elev))'
      : 'linear-gradient(180deg, rgba(52,211,153,0.08), var(--bg-elev))';

  const branchScores = result.branch_scores || {};
  const forensic = result.forensic_signals || {};
  const meta = result.metadata || {};
  const warnings = Array.isArray(result.warnings) ? result.warnings : [];

  return (
    <AnimatePresence>
      <motion.div
        initial={{ opacity: 0, y: 16, scale: 0.98 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        exit={{ opacity: 0, y: -8 }}
        transition={{ duration: 0.35, ease: 'easeOut' }}
        className="glass"
        style={{
          marginTop: 20,
          padding: '22px 24px',
          borderColor: borderBg,
          background: cardBg,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <motion.span
              initial={{ scale: 0 }}
              animate={{ scale: 1 }}
              transition={{ type: 'spring', stiffness: 260, damping: 16, delay: 0.1 }}
              style={{
                width: 14,
                height: 14,
                borderRadius: '50%',
                background: accentColor,
                flex: 'none',
              }}
            />
            <strong style={{ fontSize: '1.15rem' }}>
              {result.verdict || (isFake ? 'Manipulated / Deepfake' : isUncertain ? 'Uncertain / Borderline' : 'Authentic / Real')}
            </strong>
          </div>
          <span className="pill" style={{ color: accentColor, borderColor: borderBg }}>
            {cls} · {typeof result.confidence === 'number' ? `${result.confidence}% confidence` : 'scored'}
          </span>
        </div>

        <div style={{ display: 'flex', gap: 24, marginTop: 16 }}>
          <ProbBar label="Real" value={result.real_probability} color="var(--real)" />
          <ProbBar label="Fake" value={result.fake_probability} color="var(--fake)" />
        </div>

        {warnings.length > 0 && (
          <div
            style={{
              marginTop: 16,
              padding: '10px 14px',
              borderRadius: 8,
              border: '1px solid rgba(251,191,36,0.35)',
              background: 'rgba(251,191,36,0.06)',
              fontSize: '0.83rem',
              color: 'var(--pending)',
            }}
          >
            {warnings.map((w, idx) => (
              <div key={idx}>{w}</div>
            ))}
          </div>
        )}

        {Object.keys(branchScores).length > 0 && (
          <div style={{ marginTop: 20 }}>
            <div style={{ fontSize: '0.85rem', color: 'var(--text-dim)', marginBottom: 10 }}>
              Branch & distribution signals
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 10 }}>
              {branchScores.semantic_spatial && (
                <SignalBox
                  title="Semantic (EfficientNet-B0)"
                  value={`${Math.round((branchScores.semantic_spatial.score || 0) * 1000) / 10}% fake`}
                  sub={branchScores.semantic_spatial.label}
                />
              )}
              {branchScores.temporal_consistency && (
                <SignalBox
                  title="Temporal (ResNet-18 + LSTM)"
                  value={`${Math.round((branchScores.temporal_consistency.score || 0) * 1000) / 10}% fake`}
                  sub={branchScores.temporal_consistency.label}
                />
              )}
              {branchScores.distribution_distance && (
                <SignalBox
                  title="Mahalanobis Distance"
                  value={
                    branchScores.distribution_distance.mahalanobis_distance != null
                      ? String(branchScores.distribution_distance.mahalanobis_distance)
                      : '—'
                  }
                  sub="Ledoit-Wolf 575-D distance"
                />
              )}
            </div>
          </div>
        )}

        {Object.keys(forensic).length > 0 && (
          <div style={{ marginTop: 16 }}>
            <div style={{ fontSize: '0.85rem', color: 'var(--text-dim)', marginBottom: 8 }}>
              Handcrafted forensic cues (63-D)
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(135px, 1fr))', gap: 10 }}>
              <SignalBox title="SRM Noise Energy" value={fmtVal(forensic.srm_residual_noise)} sub="24-D residuals" />
              <SignalBox title="Texture Entropy" value={fmtVal(forensic.texture_entropy)} sub="21-D LBP/stats" />
              <SignalBox
                title="Landmark Jitter"
                value={forensic.landmark_motion_valid ? fmtVal(forensic.facial_landmark_jitter) : 'Unavailable'}
                sub={forensic.landmark_motion_valid ? 'Valid lock (12-D)' : 'Flag=0 (not tracked)'}
              />
              <SignalBox
                title="rPPG Pulse Ratio"
                value={forensic.rppg_valid ? fmtVal(forensic.rppg_biological_pulse_ratio) : 'Unavailable'}
                sub={forensic.rppg_valid ? 'Valid pulse (4-D)' : 'Flag=0 (unavailable)'}
              />
            </div>
          </div>
        )}

        {Array.isArray(result.reasons) && result.reasons.length > 0 && (
          <div style={{ marginTop: 20 }}>
            <div style={{ fontSize: '0.85rem', color: 'var(--text-dim)', marginBottom: 8 }}>
              Diagnostic summary
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 6 }}>
              {result.reasons.map((reason, i) => (
                <motion.li
                  key={i}
                  initial={{ opacity: 0, x: -6 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: 0.1 + i * 0.05 }}
                  style={{ fontSize: '0.86rem', color: 'var(--text)', lineHeight: 1.5 }}
                >
                  {reason}
                </motion.li>
              ))}
            </ul>
          </div>
        )}

        <div style={{ marginTop: 16, fontSize: '0.76rem', color: 'var(--text-dimmer)', display: 'flex', gap: 14, flexWrap: 'wrap' }}>
          {result.video_id && <span>Video ID: {result.video_id}</span>}
          {result.model_version && <span>Model: {result.model_version}</span>}
          {(result.processing_time_ms || meta.inference_time_ms) && (
            <span>Time: {result.processing_time_ms || meta.inference_time_ms} ms</span>
          )}
          {meta.device && <span>Device: {meta.device}</span>}
        </div>
      </motion.div>
    </AnimatePresence>
  );
}

function fmtVal(v) {
  return typeof v === 'number' ? String(v) : '—';
}

function SignalBox({ title, value, sub }) {
  return (
    <div
      style={{
        padding: '10px 12px',
        borderRadius: 10,
        border: '1px solid var(--border)',
        background: 'rgba(255,255,255,0.02)',
      }}
    >
      <div style={{ fontSize: '0.74rem', color: 'var(--text-dimmer)' }}>{title}</div>
      <div style={{ fontSize: '0.98rem', fontWeight: 600, marginTop: 2 }}>{value}</div>
      {sub && <div style={{ fontSize: '0.72rem', color: 'var(--text-dim)', marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

function ProbBar({ label, value, color }) {
  const pct = Math.round((value || 0) * 1000) / 10;
  return (
    <div style={{ flex: 1 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: 6 }}>
        <span style={{ color: 'var(--text-dim)' }}>{label}</span>
        <strong>{pct}%</strong>
      </div>
      <div style={{ height: 8, borderRadius: 999, background: 'rgba(255,255,255,0.08)', overflow: 'hidden' }}>
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.6, ease: 'easeOut', delay: 0.15 }}
          style={{ height: '100%', background: color }}
        />
      </div>
    </div>
  );
}
