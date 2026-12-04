import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { getMetrics } from '../api.js';
import MetricsPanel from '../components/MetricsPanel.jsx';
import Icon from '../components/Icon.jsx';

// Inference-time steps — mirrors src/api/inference.py (predict_video).
const INFERENCE = [
  { t: 'Frame sampling and face detection', d: 'One representative frame and a 16-frame sequence are sampled from the video. MTCNN crops the most prominent face from each to 224×224.' },
  { t: 'Handcrafted forensic extraction', d: 'A 63-D vector is computed from SRM noise residuals, LBP/texture statistics, facial landmark motion and an rPPG pulse estimate. Two validity flags record which cues could actually be measured.' },
  { t: 'Neural feature extraction', d: 'EfficientNet-B0 embeds the face crop (256-D). ResNet-18 + LSTM embeds the 16-frame sequence (256-D).' },
  { t: 'Fusion and distribution matching', d: 'The three outputs are concatenated into a 575-D vector. A Ledoit-Wolf Mahalanobis distance from the genuine-media distribution is appended, giving 576-D.' },
  { t: 'Scaling and classification', d: 'A saved StandardScaler and RBF-SVM return probabilities for real and fake. A margin of ±0.05 around 0.50 is reported as Uncertain.' },
];

const BRANCHES = [
  { name: 'Semantic branch', dim: '256-D', text: 'EfficientNet-B0 over a single 224×224 face crop. It projects 1280-D pooled features to a 256-D embedding and also produces its own real/fake logits, shown in results as the semantic manipulation probability.' },
  { name: 'Temporal branch', dim: '256-D', text: 'ResNet-18 extracts per-frame features from 16 ordered face crops, and a single-layer LSTM models how they evolve. It captures inconsistency between frames that a single image cannot reveal.' },
  { name: 'Forensic branch', dim: '63-D', text: '24-D SRM residual statistics, 21-D LBP and texture statistics, 12-D facial landmark motion, 4-D rPPG pulse features and 2 availability flags. Cues that cannot be measured are flagged as unavailable rather than estimated.' },
];

const RESEARCH = [
  ['Dataset adapters', 'Standardized loaders for Celeb-DF v2, DFD and extensible benchmarks.'],
  ['Identity-aware splits', 'Train, validation and test splits are grouped so the same identity does not leak across them.'],
  ['Branch training', 'The semantic and temporal networks are trained separately; the forensic branch is deterministic.'],
  ['Fusion training', 'The distribution matcher is fit on genuine training embeddings only, then the RBF-SVM is trained on fused features.'],
  ['Evaluation and ablation', 'ROC-AUC, macro-F1, balanced accuracy and EER, with ablation and robustness scripts in the repository.'],
];

const LIMITS = [
  ['Video only.', 'There is no image detector. The pipeline needs a sequence of frames.'],
  ['Built around faces.', 'If MTCNN finds no face the system falls back to the full frame, which the models were not designed for.'],
  ['Training-data dependence.', 'The models were trained on Celeb-DF v2 and DFD. New generators, codecs, compression levels or lighting conditions may behave differently.'],
  ['Imbalanced evaluation.', 'The held-out test set contains far more fake than real clips, so accuracy alone overstates real-class performance. See the evaluation above.'],
  ['Some cues can be unavailable.', 'Landmark motion and rPPG need a stable, well-lit face. When they cannot be measured they are excluded and flagged.'],
  ['An estimate, not proof.', 'Outputs are probabilities. They should inform a human review, not stand alone as evidence.'],
];

export default function Architecture() {
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getMetrics()
      .then(setMetrics)
      .catch(() => setMetrics({ ready: false, report: null, message: 'The evaluation report could not be loaded because the backend is unreachable.' }))
      .finally(() => setLoading(false));
  }, []);

  return (
    <>
      <section className="page-head">
        <div className="container">
          <div className="inner">
            <span className="eyebrow">Technology</span>
            <h1>How the Hybrid Deepfake Detector works</h1>
            <p className="lead">
              What deepfakes are, why detecting them is hard, and exactly how this project combines learned and
              handcrafted evidence to score a video.
            </p>
          </div>
        </div>
      </section>

      <div className="container section-tight">
        <div className="doc-layout">
          <nav className="toc" aria-label="On this page">
            <a href="#overview">Overview</a>
            <a href="#methodology">Hybrid methodology</a>
            <a href="#pipeline">Pipeline</a>
            <a href="#research">Research workflow</a>
            <a href="#evaluation">Evaluation</a>
            <a href="#limitations">Limitations</a>
          </nav>

          <div>
            <section className="doc-section" id="overview">
              <span className="eyebrow">Overview</span>
              <h2 className="h-section" style={{ margin: '12px 0 20px' }}>What are deepfakes, and why detect them?</h2>
              <div className="prose">
                <p>
                  <strong>Deepfakes</strong> are videos altered or generated by machine learning, most often by swapping
                  or re-animating a face so that a person appears to say or do something they did not.
                </p>
                <p>
                  They matter because convincing synthetic media can mislead audiences, enable fraud and erode trust in
                  genuine footage. Detection gives reviewers an additional signal when deciding whether a clip can be
                  trusted.
                </p>
                <p>
                  It is also an arms race: generators improve, so any single detection cue ages quickly. That is the
                  motivation for combining several independent kinds of evidence.
                </p>
              </div>
            </section>

            <section className="doc-section" id="methodology">
              <span className="eyebrow">Hybrid methodology</span>
              <h2 className="h-section" style={{ margin: '12px 0 8px' }}>Three branches, one decision.</h2>
              <p className="prose" style={{ marginBottom: 28 }}>
                Each branch looks at the clip differently. Their outputs are fused into a single representation, so the
                final classifier can weigh spatial, temporal and physical evidence together.
              </p>
              <ul className="branch-list">
                {BRANCHES.map((b) => (
                  <li key={b.name}>
                    <h3>{b.name}</h3>
                    <span className="dim">{b.dim}</span>
                    <p>{b.text}</p>
                  </li>
                ))}
              </ul>
              <div className="callout info" style={{ marginTop: 28 }}>
                <Icon name="layers" />
                <p>
                  <strong>Fusion:</strong> 256 + 256 + 63 = 575-D, plus a 1-D Ledoit-Wolf Mahalanobis distance from the
                  genuine-media distribution = 576-D, scored by an RBF-SVM.
                </p>
              </div>
            </section>

            <section className="doc-section" id="pipeline">
              <span className="eyebrow">Pipeline</span>
              <h2 className="h-section" style={{ margin: '12px 0 8px' }}>What happens when you upload a video.</h2>
              <p className="prose">These are the stages the server runs, in order, for every analysis.</p>
              <ol className="timeline">
                {INFERENCE.map((s, i) => (
                  <li key={s.t}>
                    <span className="n">{i + 1}</span>
                    <div><h3>{s.t}</h3><p>{s.d}</p></div>
                  </li>
                ))}
              </ol>
            </section>

            <section className="doc-section" id="research">
              <span className="eyebrow">Research workflow</span>
              <h2 className="h-section" style={{ margin: '12px 0 20px' }}>How the models were prepared.</h2>
              <ul className="rows">
                {RESEARCH.map(([t, d], i) => (
                  <li key={t}><span className="num">0{i + 1}</span><h3>{t}</h3><p>{d}</p></li>
                ))}
              </ul>
            </section>

            <section className="doc-section" id="evaluation">
              <span className="eyebrow">Evaluation</span>
              <h2 className="h-section" style={{ margin: '12px 0 8px' }}>Measured on a held-out test set.</h2>
              <p className="prose" style={{ marginBottom: 24 }}>
                These figures are read live from the saved evaluation report on the server. Nothing here is estimated or
                hard-coded in the interface.
              </p>
              <MetricsPanel metrics={metrics} loading={loading} />
            </section>

            <section className="doc-section" id="limitations">
              <span className="eyebrow">Limitations</span>
              <h2 className="h-section" style={{ margin: '12px 0 20px' }}>What to keep in mind.</h2>
              <ul className="limit-list">
                {LIMITS.map(([b, t]) => (
                  <li key={b}><Icon name="alert" /><span><b>{b}</b> {t}</span></li>
                ))}
              </ul>
              <div style={{ marginTop: 40 }}>
                <Link to="/analyze" className="btn btn-primary btn-lg">Analyze Media <Icon name="arrow" /></Link>
              </div>
            </section>
          </div>
        </div>
      </div>
    </>
  );
}
