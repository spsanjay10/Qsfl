# QSFL-CAAD: IEEE Conference Paper Outline
## Quantum-Safe Federated Learning with Client Anomaly and Attack Detection

> **Target Length**: 6-8 pages (IEEE two-column format)  
> **Template**: IEEE Conference Proceedings Template  
> **Target Venues**: IEEE INFOCOM, ICDCS, CNS, GLOBECOM, or ICC

---

## Paper Title Options

Choose one that best reflects your emphasis:

1. **Security Focus**:  
   *"QSFL-CAAD: Securing Federated Learning with Post-Quantum Cryptography and Explainable Anomaly Detection"*

2. **Anomaly Detection Focus**:  
   *"Explainable Byzantine Detection in Federated Learning: A SHAP-Enhanced Isolation Forest Approach with Quantum-Safe Security"*

3. **Comprehensive**:  
   *"Towards Quantum-Resistant Federated Learning: An Integrated Framework for Post-Quantum Security and AI-Driven Attack Detection"*

---

## Abstract (150-250 words)

### Template Structure:

```
[PROBLEM - 2 sentences]
Federated learning (FL) enables collaborative machine learning while preserving data privacy, but remains vulnerable to Byzantine attacks from malicious clients and future threats from quantum computing. Existing defense mechanisms address these challenges in isolation, leaving systems exposed to sophisticated multi-vector attacks.

[GAP - 1 sentence]
To date, no framework provides integrated protection combining post-quantum cryptography (PQC) with interpretable anomaly detection for federated learning environments.

[SOLUTION - 2-3 sentences]
We present QSFL-CAAD, a novel framework that integrates CRYSTALS-Kyber for quantum-safe key exchange, CRYSTALS-Dilithium for digital signatures, and an Isolation Forest-based anomaly detector enhanced with SHAP explanations. Our approach extracts comprehensive statistical features from model updates—including magnitude, sparsity, skewness, and kurtosis—to identify malicious participants while providing human-interpretable explanations for flagged anomalies.

[RESULTS - 2 sentences]
Experimental evaluation demonstrates [X]% detection accuracy on poisoning attacks with [Y]% false positive rate, while PQC operations introduce only [Z] ms overhead per communication round. The system successfully defends against label-flipping, gradient-scaling, and model replacement attacks.

[SIGNIFICANCE - 1 sentence]
QSFL-CAAD represents the first integrated solution preparing federated learning for the post-quantum era while maintaining robustness against contemporary Byzantine threats.
```

### Placeholders to Fill with Experiments:
- `[X]%` — Detection accuracy (run experiments)
- `[Y]%` — False positive rate
- `[Z] ms` — Cryptographic overhead

---

## I. Introduction (0.75-1 page)

### Structure:

#### Paragraph 1: Context & Motivation
- Federated learning adoption is growing (cite industry examples)
- Privacy-preserving nature makes it ideal for healthcare, finance, IoT
- Two major emerging threats: (1) Byzantine/malicious clients, (2) quantum computing

**Key sentences to include:**
> "As organizations increasingly adopt federated learning for privacy-sensitive applications, ensuring the security and integrity of the distributed training process becomes paramount."

> "The advent of cryptographically relevant quantum computers (CRQCs) poses an existential threat to current public-key cryptosystems, necessitating the adoption of post-quantum cryptographic primitives."

#### Paragraph 2: Research Gap
- Existing Byzantine-resilient FL methods (Krum, Trimmed Mean, Median) lack explainability
- Current PQC-FL research is limited (cite any existing work)
- No integrated solution exists

**Key sentence:**
> "While Byzantine-resilient aggregation methods and post-quantum cryptographic protocols have been studied independently, their integration with explainable AI-driven detection remains unexplored."

#### Paragraph 3: Contributions (CRITICAL - Use Bullet Points)

**Our key contributions are:**
1. **Integrated PQC-FL Framework**: First federated learning system combining CRYSTALS-Kyber key exchange and CRYSTALS-Dilithium signatures with secure aggregation.

2. **Explainable Anomaly Detection**: Novel feature extraction pipeline capturing magnitude, sparsity, distribution shape (skewness, kurtosis), and layer-wise statistics, combined with SHAP explanations for interpretable detection.

3. **Reputation-Aware Aggregation**: Dynamic client weighting based on historical anomaly scores, cryptographic verification status, and contribution quality.

4. **Comprehensive Evaluation**: Extensive experiments against label-flipping, gradient-scaling, and backdoor attacks, demonstrating [X]% detection with [Y] ms overhead.

#### Paragraph 4: Paper Organization
> "The remainder of this paper is organized as follows. Section II reviews related work. Section III presents the system model and threat model. Section IV details our proposed framework. Section V describes the implementation. Section VI presents experimental evaluation. Section VII discusses limitations, and Section VIII concludes."

---

## II. Related Work (0.75-1 page)

### Organize into Three Subsections:

### A. Byzantine-Resilient Federated Learning
| Method | Citation | Limitation Your Work Addresses |
|--------|----------|-------------------------------|
| Krum | [Blanchard et al., NeurIPS 2017] | No explainability, assumes bounded attackers |
| Trimmed Mean | [Yin et al., ICML 2018] | Coordinate-wise, misses structured attacks |
| Median | [Yin et al., ICML 2018] | High variance in non-iid settings |
| FoolsGold | [Fung et al., 2020] | Assumes Sybil attacks specifically |
| FLTrust | [Cao et al., NDSS 2021] | Requires trusted root dataset |

**Your differentiation**: Unlike rule-based methods, QSFL-CAAD uses ML-based detection with explainability.

### B. Anomaly Detection in Federated Learning
- Discuss: Autoencoders for FL, statistical outlier detection
- Gap: Lack of SHAP/interpretable explanations
- Gap: No integration with cryptographic security

### C. Post-Quantum Cryptography in Distributed Systems
- NIST PQC standardization (Kyber, Dilithium selected 2024)
- Limited FL-specific PQC research
- Your contribution: First practical integration

**Closing paragraph:**
> "To the best of our knowledge, QSFL-CAAD is the first framework to integrate post-quantum cryptographic primitives with explainable machine learning-based anomaly detection for federated learning."

---

## III. System Model and Threat Model (0.5-0.75 page)

### A. System Model

**Components (describe each):**
1. **Central Server**: Coordinates training, aggregates updates, runs anomaly detection
2. **N Clients**: Hold local data, perform local training, submit updates
3. **Communication**: Client ↔ Server over potentially insecure network

**Include Figure 1: System Architecture Diagram**
```
┌─────────────────────────────────────────────────────────────────┐
│                         QSFL-CAAD Server                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │ PQ Security  │  │   Anomaly    │  │     Aggregation      │  │
│  │    Layer     │  │  Detection   │  │       Engine         │  │
│  │ ─────────────│  │ ─────────────│  │ ────────────────────│  │
│  │ • Kyber KEM  │  │ • Isolation  │  │ • Reputation Mgmt   │  │
│  │ • Dilithium  │  │   Forest     │  │ • Weighted Avg      │  │
│  │ • Session    │  │ • SHAP       │  │ • Secure Agg        │  │
│  │   Mgmt       │  │ • Features   │  │                     │  │
│  └──────────────┘  └──────────────┘  └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
          ▲                    ▲                    ▲
          │  PQ-Encrypted      │  Verified          │
          │  Channel           │  Updates           │
    ┌─────┴─────┐        ┌─────┴─────┐        ┌─────┴─────┐
    │  Client 1 │        │  Client 2 │   ...  │  Client n │
    │ (Honest)  │        │(Malicious)│        │ (Honest)  │
    └───────────┘        └───────────┘        └───────────┘
```

### B. Threat Model

**Adversary Capabilities:**
1. **Byzantine Clients**: Up to f < n/3 clients may be malicious
2. **Attack Types**:
   - Label-flipping attacks
   - Gradient scaling/boosting
   - Model replacement (backdoor)
   - Sybil attacks (multiple identities)
3. **Quantum Adversary**: Store-now-decrypt-later (SNDL) attacks; future CRQC access

**Security Assumptions:**
- Server is honest-but-curious (follows protocol but may observe)
- Honest clients follow protocol faithfully
- Secure random number generation available
- CRYSTALS algorithms remain quantum-resistant

**What we do NOT defend against:**
- Compromised server
- Side-channel attacks on clients
- Privacy attacks (out of scope; focus is integrity)

---

## IV. Proposed Framework: QSFL-CAAD (1.5-2 pages)

### A. Post-Quantum Security Layer

#### 1. Key Exchange Protocol (CRYSTALS-Kyber)
Describe the client registration and session establishment:

```
Algorithm 1: Quantum-Safe Session Establishment
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INPUT: Client ID c_id
OUTPUT: Session with shared secret K

1. Server: (pk_server, sk_server) ← Kyber.KeyGen()
2. Client: (pk_client, sk_client) ← Kyber.KeyGen()
3. Client → Server: pk_client
4. Server: (ct, K) ← Kyber.Encapsulate(pk_client)
5. Server → Client: ct
6. Client: K ← Kyber.Decapsulate(ct, sk_client)
7. Both parties now share secret K for symmetric encryption
```

**Technical details from your implementation:**
- Security level: Kyber-768 (NIST Level 3)
- Key sizes, ciphertext sizes
- Session timeout management

#### 2. Digital Signatures (CRYSTALS-Dilithium)
All model updates are signed:

```
Algorithm 2: Signed Model Update Submission
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INPUT: Model update Δw, Client private key sk
OUTPUT: Signed update (Δw, σ)

1. σ ← Dilithium.Sign(sk, H(Δw))
2. return (Δw, σ)

Server Verification:
1. valid ← Dilithium.Verify(pk_client, H(Δw), σ)
2. if not valid: REJECT update
```

### B. Feature Extraction for Anomaly Detection

**Table 1: Extracted Features from Model Updates**

| Feature Category | Features | Rationale |
|-----------------|----------|-----------|
| **Magnitude** | L1 norm, L2 norm, Max value | Detect gradient scaling attacks |
| **Statistical** | Mean, Std, Variance | Baseline update characteristics |
| **Distribution Shape** | Skewness, Kurtosis | Detect non-normal poisoning patterns |
| **Sparsity** | Zero ratio, Near-zero ratio | Identify unusual update patterns |
| **Layer-wise** | Per-layer norms, ratios | Detect targeted layer attacks |
| **Temporal** | Δ from previous round | Detect sudden behavioral changes |

**Formal definitions:**
- Skewness: γ₁ = E[(X-μ)³] / σ³
- Kurtosis: γ₂ = E[(X-μ)⁴] / σ⁴ - 3

### C. Isolation Forest Anomaly Detection

**Why Isolation Forest?**
1. Unsupervised — no labeled attack data needed
2. Efficient — O(n log n) complexity
3. Robust to high-dimensional data
4. Outlier isolation principle maps well to anomaly detection

**Algorithm 3: Anomaly Detection Pipeline**
```
INPUT: Model update u from client c
OUTPUT: Anomaly score s, Is_anomaly flag, SHAP explanation

1. f ← FeatureExtractor.extract(u)   // Extract feature vector
2. s ← IsolationForest.score(f)      // Get anomaly score
3. is_anomaly ← (s < threshold θ)    // Classify
4. if is_anomaly:
5.     explanation ← SHAP.explain(f) // Generate explanation
6. return (s, is_anomaly, explanation)
```

### D. SHAP-Based Explainability

**Why SHAP?**
- Theoretically grounded (Shapley values)
- Model-agnostic
- Local + global interpretability
- Helps operators understand WHY a client is flagged

**Example SHAP output:**
```
Client-X flagged as ANOMALOUS (score: -0.42)
Top contributing features:
  • gradient_norm: +0.35 (unusually high)
  • kurtosis: +0.22 (heavy tails detected)
  • layer_3_ratio: +0.18 (suspicious layer targeting)
```

### E. Reputation-Aware Aggregation

**Client Weight Calculation:**
```
w_i = α × consistency_score_i + β × anomaly_history_i + γ × crypto_valid_i
```

Where:
- `consistency_score`: How similar to other honest clients
- `anomaly_history`: Rolling average of anomaly scores
- `crypto_valid`: 1 if all signatures verified, 0 otherwise

**Aggregation:**
```
G_new = Σ (w_i × Δw_i) / Σ w_i   (for clients where is_anomaly = False)
```

---

## V. Implementation (0.5-0.75 page)

### A. Technology Stack

| Component | Technology | Version |
|-----------|------------|---------|
| Backend | Python | 3.9+ |
| PQ Cryptography | `cryptography` library with Kyber/Dilithium | Latest |
| ML Framework | TensorFlow/NumPy | 2.x |
| Anomaly Detection | scikit-learn (Isolation Forest) | 1.0+ |
| Explainability | SHAP | 0.41+ |
| Dashboard | React + TypeScript + Vite | 18.x |
| Real-time | Socket.IO | 4.x |
| Deployment | Docker Compose | - |

### B. System Components

**Code reference (do NOT include raw code, use pseudocode):**
- `pq_security/manager.py`: PQCryptoManager class
- `anomaly_detection/isolation_forest_detector.py`: IsolationForestDetector
- `anomaly_detection/shap_explainer.py`: SHAP integration
- `federated_learning/client_simulation.py`: HonestClient, MaliciousClient

### C. Deployment Architecture

Reference your `docker-compose.yml`:
- Microservices architecture
- Redis for session management
- PostgreSQL for persistence
- Prometheus/Grafana for monitoring

---

## VI. Experimental Evaluation (1.5-2 pages)

### A. Experimental Setup

**Dataset:**
- MNIST / CIFAR-10 / FEMNIST (choose based on FL benchmarks)
- Non-IID partitioning using Dirichlet distribution (α = 0.5)

**Configuration:**
| Parameter | Value |
|-----------|-------|
| Total clients | 100 |
| Clients per round | 10 |
| Malicious fraction | 10%, 20%, 30% |
| Local epochs | 5 |
| Batch size | 32 |
| Learning rate | 0.01 |
| Kyber security level | 3 (Kyber-768) |
| Dilithium security level | 3 |
| Isolation Forest contamination | 0.1 |

**Attack Scenarios:**
1. **Label Flip**: Flip labels 0↔1
2. **Gradient Scale**: Multiply gradients by factor k ∈ {5, 10, 100}
3. **Sign Flip**: Negate gradient signs
4. **Backdoor**: Inject trigger pattern

### B. Evaluation Metrics

**Detection Performance:**
- Precision, Recall, F1-Score
- AUC-ROC curve
- False Positive Rate (FPR), False Negative Rate (FNR)

**Model Performance:**
- Test accuracy under attack
- Accuracy degradation vs. no attack baseline

**Overhead:**
- Cryptographic computation time (ms)
- Communication overhead (bytes)
- Memory usage

### C. Results

**Table 2: Detection Performance Across Attack Types**
| Attack Type | Precision | Recall | F1 | AUC |
|-------------|-----------|--------|----|----|
| Label Flip | TBD | TBD | TBD | TBD |
| Gradient Scale (5x) | TBD | TBD | TBD | TBD |
| Gradient Scale (100x) | TBD | TBD | TBD | TBD |
| Sign Flip | TBD | TBD | TBD | TBD |
| Backdoor | TBD | TBD | TBD | TBD |

**Figure 2: ROC Curves for Different Attack Scenarios**
(Generate using your evaluation code)

**Table 3: Model Accuracy Under Attack**
| Defense Method | No Attack | 20% Label Flip | 20% Gradient Scale |
|----------------|-----------|----------------|-------------------|
| FedAvg (no defense) | 97% | TBD | TBD |
| Krum | 97% | TBD | TBD |
| Trimmed Mean | 97% | TBD | TBD |
| **QSFL-CAAD (Ours)** | 97% | TBD | TBD |

**Figure 3: Accuracy Convergence Over Rounds**
(Show with/without attacks, with/without defense)

### D. Overhead Analysis

**Table 4: Cryptographic Overhead**
| Operation | Time (ms) | Size (bytes) |
|-----------|-----------|--------------|
| Kyber KeyGen | TBD | TBD |
| Kyber Encapsulation | TBD | TBD |
| Dilithium Sign | TBD | TBD |
| Dilithium Verify | TBD | TBD |
| Total per round | TBD | TBD |

**Figure 4: Scalability — Overhead vs. Number of Clients**

### E. Ablation Study

| Configuration | F1 Score | Accuracy |
|---------------|----------|----------|
| Full QSFL-CAAD | TBD | TBD |
| Without PQC | TBD | TBD |
| Without SHAP | TBD | TBD |
| Without Skewness/Kurtosis features | TBD | TBD |
| Isolation Forest only (no reputation) | TBD | TBD |

---

## VII. Discussion (0.5 page)

### A. Security Analysis
- Prove resistance to quantum attacks (asymptotic security)
- Analyze detection bounds

### B. Limitations
1. Assumes server is honest (future work: decentralized server)
2. SHAP computation adds latency for real-time systems
3. Isolation Forest requires periodic retraining
4. Current evaluation on image classification; other domains unexplored

### C. Comparison with State-of-the-Art
Discuss why QSFL-CAAD outperforms Krum, FLTrust, etc.

---

## VIII. Conclusion and Future Work (0.25 page)

### Conclusion
> "We presented QSFL-CAAD, a novel framework integrating post-quantum cryptographic primitives with explainable anomaly detection for federated learning. Our experimental evaluation demonstrated [X]% detection accuracy against Byzantine attacks with only [Y] ms cryptographic overhead. QSFL-CAAD represents a significant step toward securing federated learning for the post-quantum era."

### Future Work
1. Differential privacy integration
2. Decentralized/blockchain-based trust management
3. Hardware acceleration for PQC operations
4. Extension to vertical/split federated learning
5. Formal security proofs

---

## References (25-35 citations)

### Must-Cite Papers:

**Federated Learning:**
- McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data" (FedAvg), AISTATS 2017

**Byzantine Resilience:**
- Blanchard et al., "Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent", NeurIPS 2017 (Krum)
- Yin et al., "Byzantine-Robust Distributed Learning", ICML 2018

**Post-Quantum:**
- NIST Post-Quantum Cryptography Standardization (2024)
- Kyber specification paper
- Dilithium specification paper

**SHAP:**
- Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions", NeurIPS 2017

**Anomaly Detection:**
- Liu et al., "Isolation Forest", ICDM 2008

---

## Checklist Before Submission

- [ ] Use IEEE conference template (download from IEEE)
- [ ] Paper is within page limit (typically 6-8 pages)
- [ ] All figures are high resolution (300+ DPI)
- [ ] All tables fit within column width
- [ ] All experiments are reproducible (document seeds)
- [ ] Code available (optional but recommended: GitHub/Zenodo)
- [ ] All references are properly formatted (IEEE style)
- [ ] Abstract is within word limit
- [ ] Spell-check and grammar review complete
- [ ] All author names and affiliations correct
- [ ] Acknowledgments section (funding sources)
- [ ] Conflict of interest declaration

---

## Appendix: Experiment Code Snippets

### Running Detection Experiments
```bash
# From project root
python demo_system_capabilities.py --mode=evaluation
```

### Generating Figures
```python
# Use plotting utilities in visualization_dashboard.py
# Export as PDF for IEEE papers
```

---

*Document prepared for QSFL-CAAD IEEE conference paper submission*
*Last updated: January 2026*
