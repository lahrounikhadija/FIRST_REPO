# Critical Review: "Event-Triggered Federated DQN for Predictive Spectrum Sensing in IoT"

**Reviewer:** Independent Technical Review  
**Date:** May 2026  
**Scope:** Conference paper assessment + roadmap for high-quality journal submission  

---

## EXECUTIVE SUMMARY

The paper addresses a legitimate and timely problem: energy-aware cooperative spectrum sensing for CR-IoT using federated reinforcement learning. The framing is coherent, the simulation code is well-structured, and the authors show commendable intellectual honesty by reporting a statistically insignificant reward result (p = 0.79). However, the work has **one disqualifying issue for the conference submission as-is** (Table II is an unfilled placeholder), **four significant technical concerns**, and **several micro-level issues** that together prevent this from being published in a high-quality journal without substantial revision. The paper is best treated as a solid prototype that requires a full experimental overhaul before journal submission.

---

## PART I — MACRO-LEVEL ASSESSMENT

### 1.1 Problem Relevance and Positioning

**Strengths.** The intersection of federated learning, DQN-based spectrum sensing, and TinyML for CR-IoT is genuinely relevant. The MAC–PHY coupling via K_active tracking is a real gap in the literature — most FL-CSS papers do assume a static K = N and ignore the feedback between the duty-cycle policy and cooperative diversity.

**Weaknesses.** The novelty is incremental. Event-triggered FL is not new (Wang et al. 2024, Hosseinalipour et al. 2022, both cited). DQN for spectrum sensing is not new. The contribution is their *combination with an energy-consistent reward*, which is a reasonable but modest advance. The paper's framing of "four contributions" is somewhat inflated; contributions 1 and 2 (POMDP formulation and energy-consistent reward) are design choices, not standalone results. Contribution 4 (conditional ROC at measured K̄) is an analytical observation, not a novel method.

**Assessment:** The positioning is acceptable for a conference but will require a substantially deeper novelty argument for a journal.

---

### 1.2 The Disqualifying Issue: Table II is a Placeholder

This is a hard factual problem that must be stated clearly.

Table II in the submitted paper contains the following text in the right margin of the table body:

> *"Fill from run_tau_drift_sensitivity() before final submission."*

The Reward and Comm.(J) columns contain only dashes. The function `run_tau_drift_sensitivity()` exists in the simulation code and would produce these numbers, but **it was never executed and its output was never inserted into the manuscript**. 

This means the paper was submitted to the conference with a known incomplete table. The Upload fraction column contains only qualitative approximations ("≈50%", ">80%", etc.) and no actual reward values or communication energy figures for any τ_drift setting. **This is a submission error that invalidates Contribution 3's supporting evidence.**

**Required action:** Run `run_tau_drift_sensitivity()` across all five τ_drift values with at least 5 seeds and fill the table with actual numbers, including confidence intervals.

---

### 1.3 Critical Numerical Inconsistency Between the IMAS Abstract and the IEEE Paper

The two uploaded documents report materially different results for what appears to be the same experiment:

| Metric | IMAS Abstract | IEEE Paper |
|--------|---------------|------------|
| FL energy reduction | **46.5%** | **44.7%** |
| Proposed reward | **233 ± 10** | **214.5 ± 58.4** |
| Periodic FedAvg reward | **214 ± 12** | **203.9 ± 49.2** |

The discrepancy in reward standard deviation is especially alarming: the IMAS version reports σ ≈ 10–12, while the IEEE paper reports σ ≈ 49–58 for the same methods at the same SNR. These cannot both be correct for five seeds at −15 dB Rayleigh fading. A difference of σ = 10 vs σ = 58 is not a minor rounding artifact — it suggests the two documents describe results from two different code versions, different random seeds, or different parameter configurations. 

**This inconsistency must be resolved before any further submission.** Only one set of numbers is correct, and only the code that actually generated them should be submitted alongside the paper. The IEEE paper's numbers (high variance, wide confidence intervals) are more physically credible for −15 dB SNR and should be treated as canonical.

---

### 1.4 The Main Reward Claim Is Not a Result

The paper's abstract states that the proposed method achieves "a numerically higher mean reward (214.5 ± 58.4 versus 203.9 ± 49.2)." In Section V.F, the authors correctly report Welch's t-test: t = 0.28, p = 0.79 — not significant at α = 0.05. 

This is the right thing to do statistically. However, the consequence is that the abstract and introduction frame a non-result as a positive finding. The true robust result is only the 44.7% energy reduction, and that is **deterministic by construction**: if you trigger fewer uploads, you spend less energy on FL communication. No statistical test is needed to establish it.

**The paper's only empirically novel and statistically robust result is the upload reduction.** The question is whether reward is preserved — and this is precisely what five seeds cannot answer at this variance level. With σ ≈ 58 and n = 5, the minimum detectable effect at 80% power is approximately 1.37σ ≈ 80 reward units. The observed difference is +10.5 units, more than seven times smaller than the detectable threshold.

**Required action for journal:** Run a minimum of n = 20 seeds. A power analysis should be reported. The paper should frame its reward result honestly as "inconclusive within this statistical budget" rather than as a positive directional trend.

---

### 1.5 The Inconvenient Truth: Tabular Q-Learning Wins

Table III shows:

| Method | Reward | ΔK |
|--------|--------|----|
| Tabular Q-Learning | **236.9 ± 53.4** | **1.02 ± 0.17** |
| Proposed (DQN + ET-FL) | 214.5 ± 58.4 | 0.82 ± 0.41 |
| Periodic FedAvg | 203.9 ± 49.2 | 0.66 ± 0.40 |

The Tabular Q-agent achieves the highest reward, the largest K_active asymmetry (ΔK), zero FL communication cost, and the tightest confidence intervals. The proposed method does not outperform its simplest learning baseline on any metric except communication energy reduction — and Tabular Q has zero communication energy by design.

The authors acknowledge this (Section V.F) and argue it is due to the controlled setting. This is plausible but unproven. The paper needs at least one experiment where the DQN demonstrably wins — for example, with a larger state space, continuous signal statistics, or non-stationary channels — to justify the more complex method.

---

## PART II — MICRO-LEVEL TECHNICAL ISSUES

### 2.1 The "Energy-Consistent" Reward Is Nearly Energy-Free

The reward function (Eq. 4) uses c = 0.01, with energy costs measured in mJ. The resulting energy penalties are:

- Successful sense: −0.01 × 65 mJ = **−0.65 units** vs. base reward +10
- Collision: −0.01 × 15 mJ = **−0.15 units** vs. base reward −10

The energy component contributes at most **6.5%** of the reward signal. The "energy-consistent" framing implies the reward gradient is meaningfully shaped by energy consumption, but a coefficient this small means the agent is primarily guided by binary outcomes (success/collision), not by energy. This is not wrong — the battery level appears in the state and provides indirect energy awareness — but the reward design contribution is overstated. A proper ablation study (varying c across e.g. {0.001, 0.01, 0.1, 1.0}) would reveal whether the "energy-consistent" reward formulation actually changes learned policy behaviour.

### 2.2 The EFL = 200 mJ Justification Is Insufficiently Grounded

The paper attributes EFL = 200 mJ to reference [18] (Banbury et al., MicroNets, MLSys 2021). That paper reports **inference** energy costs for TinyML models on microcontrollers — not transmission energy for a 3 kB FL upload over LoRa or any wireless protocol.

A 3 kB payload over LoRa SF12 at 250 bps occupies approximately 96 seconds of airtime at ~18 mW TX power, giving ~1.7 J — far more than 200 mJ. At SF7 (5.5 kbps), airtime drops to ~4.4 s at ~50 mW, giving ~220 mJ ≈ 200 mJ. This is physically plausible only for a specific LoRa configuration, which is never stated.

**Required action:** State explicitly the wireless protocol, data rate, TX power, and payload size that yield 200 mJ. If LoRa is intended, specify the spreading factor and bandwidth. This is a first-order parameter in the energy model and cannot be left as an undocumented assumption.

### 2.3 Missing Baseline B2: A Numbering Anomaly

The baselines are labelled B1, B3, B4 — B2 is absent. This strongly suggests a baseline was removed from the paper without renumbering the others. What was B2? If it was a threshold-based duty-cycling policy or a random-trigger FL method, its absence weakens the comparison. This must be clarified.

### 2.4 The FedAvg Aggregation Excludes Well-Performing Agents From Receiving Updates

The event-trigger rule (Eq. 6–7) aggregates only agents with R̄ᵢ < τ_drift and then broadcasts the averaged model **only to S** (the triggered subset). Agents with R̄ᵢ ≥ τ_drift neither contribute to nor receive the global model update.

This has an unexamined failure mode: if the global model improves significantly during a round, well-performing agents permanently miss that update. They may later degrade under channel non-stationarity and never recover if they remain above τ_drift. Furthermore, the FedAvg of only underperforming agents may converge toward a suboptimal average, which well-performing agents then never receive. The code confirms this behaviour (lines 650–675): only the triggered subset S participates in both upload and download.

This is a novel asymmetric-information FL design choice, but its theoretical properties are unexplored in the paper. It is not straightforwardly equivalent to FedAvg and should not be presented as a simple variant of it without analysis.

### 2.5 Both Policy and Target Networks Are Reset After FedAvg

In `DQNAgent.set_weights()` (line 546–547 of the code), the global weights are applied to both `policy_net` and `target_net`. The code comment acknowledges this causes "a brief reward dip" but treats it as an acceptable trade-off. However, resetting the target network also resets the Bellman stability anchor. In a multi-agent setting, 10 agents simultaneously receiving a new target network after aggregation can destabilise training across all agents simultaneously. This is a known pitfall in federated DRL and should be discussed and empirically shown not to cause convergence issues (e.g., by tracking TD-error variance around aggregation episodes).

### 2.6 The POMDP Label Is Technically Imprecise

The paper calls the formulation a "POMDP" because the true PU state (H0/H1) is unobservable. This is correct terminology. However, the solution method — standard DQN on a history-augmented state — is technically an approximate approach to solving a POMDP, not a POMDP solver. True POMDP methods (QMDP, belief-space planning, recurrent policy networks) explicitly model the belief over hidden states. Using a 3-step decision history as a state approximation is a common and pragmatic approach, but it should be described as a "POMDP approximation via finite history augmentation," not simply as a POMDP approach. Reviewers at top journals will notice this distinction.

### 2.7 The CFAR Threshold Uses Only H0 Statistics, But H1 Detection Is Evaluated

The local threshold is set as µ₀ + 2σ₀ based purely on the null hypothesis distribution, yielding P_fa^loc ≈ 2.3%. Under H1, the signal-plus-noise distribution has a different mean and variance (Eq. 1), and the local detection probability depends on the instantaneous SNR γᵢ drawn from an exponential distribution. The cooperative ROC (Eq. 2) correctly averages over this, but the paper never reports the marginal local P_d (single-node, averaged over Rayleigh fading) at −15 dB SNR. At mean SNR = −15 dB with Ns = 1000, this value is in the range of 0.05–0.15 — barely above chance. This contextualises why K-node cooperation is necessary, and should be stated explicitly.

### 2.8 The K_active Asymmetry (ΔK = 0.82) Is Modest and Margin-Dependent

The paper presents ΔK = 0.82 ± 0.41 as evidence that "agents have internalised the MAC–PHY coupling." However, K_active|H0 = 7.24 and K_active|H1 = 6.41 with σ = 1.26 and 1.64 respectively. The confidence bands substantially overlap: a one-sided t-test on this difference would not be significant at α = 0.05 (rough estimate: t ≈ 0.82/0.41 ≈ 2.0, which at n = 5 gives p ≈ 0.06). The paper claims this asymmetry is "the fingerprint of predictive sensing" but does not test whether ΔK > 0 is statistically distinguishable from zero under the experimental setup.

### 2.9 The State Vector Uses the Previous Slot's Test Statistic, Not the Current One

The state is defined as sₜ = [T̃ₜ₋₁, Bₜ/Bmax, Dₜ₋₁, Dₜ₋₂, Dₜ₋₃]. The energy detector statistic T̃ₜ₋₁ is from the **previous** slot, because the agent must decide whether to sense **before** drawing the current test statistic. This is physically correct for a predictive sensing formulation, but it means the observation is always one step delayed. The paper does not discuss whether including a recurrent state (LSTM or GRU) over a longer history would meaningfully improve performance, which is a natural extension.

### 2.10 Cooperative ROC Curve Is Presented as a Validation, Not a Comparison

Fig. 4(a) shows the cooperative ROC for K ∈ {1,3,5,10} and validates Eq. (2). This is theoretical confirmation of a known result (Atapattu et al. 2011, cited as [5]), not a new finding. Fig. 4(b) overlays the proposed method's operating point. There is no comparison of the proposed method's ROC against the periodic FedAvg baseline at their respective empirical K̄_active|H1 values. This would be the scientifically correct comparison: does the proposed method's lower communication cost come at a measurable detection cost relative to periodic FedAvg, not just relative to the idealised K = N curve?

---

## PART III — ROADMAP TO JOURNAL SUBMISSION

The following experiments and revisions are required, in priority order, for a submission targeting IEEE Transactions on Wireless Communications, IEEE Transactions on Cognitive Communications and Networking, or IEEE Internet of Things Journal.

### Priority 1 — Must Have (Non-Negotiable for Any Submission)

1. **Fill Table II.** Run `run_tau_drift_sensitivity()` with 5 seeds across all τ_drift ∈ {100, 120, 150, 180, 200} and insert the actual Reward ± std and Comm.(J) values. The current table is not publishable in any venue.

2. **Resolve the IMAS/IEEE numerical inconsistency.** Determine which set of results is correct, document the exact code version (git commit hash or tagged release) that produced the canonical numbers, and ensure the paper and code are in strict correspondence.

3. **Increase seed count to n ≥ 20.** At −15 dB SNR with σ_reward ≈ 58, five seeds provide insufficient statistical power to detect differences smaller than ~80 reward units. Report a formal power analysis.

4. **Justify EFL = 200 mJ with a protocol derivation.** Specify the wireless interface (LoRa, BLE, WiFi), modulation parameters, payload size, and power level. Add a table or footnote showing the derivation.

5. **Add ablation on c (energy cost coefficient).** Test at minimum c ∈ {0.001, 0.01, 0.1} to show whether the "energy-consistent" reward design choice actually changes policy behaviour and outcomes.

### Priority 2 — Required for Journal Novelty

6. **SNR sweep from −20 dB to −5 dB.** Report reward, ΔK, and FL energy reduction as a function of SNR. This is the single most important missing experiment — it shows the regime of applicability and how the energy–detection trade-off evolves with link quality. The authors mention ΔK ≈ 2.1 at −10 dB but provide no figure or table.

7. **Add a scenario where DQN outperforms Tabular-Q.** Include at least one experiment with: (a) a larger or continuous state space (e.g., incorporating raw T statistics, not just binary decisions), or (b) non-stationary PU traffic (channel drifts during training). Without this, the paper cannot justify the added complexity of DQN over a lookup table.

8. **Add a proper event-triggered FL baseline.** Compare the proposed trigger (reward-below-threshold) against at least one alternative trigger rule: gradient-norm threshold, weight divergence (cosine similarity), or random trigger with the same average upload rate. This isolates whether the *performance-based* trigger is superior to any trigger that achieves the same upload fraction.

9. **Test statistical significance of ΔK > 0.** Perform a one-sided Welch's t-test on the H0 vs H1 K_active distributions for the proposed method to confirm the asymmetry is statistically real.

10. **Fix the B2 baseline gap.** Identify and either include the missing B2 baseline or renumber the baselines consecutively.

### Priority 3 — Recommended for Impact

11. **Non-stationary PU traffic.** Introduce a drift in P01/P10 mid-training (e.g., at episode 100). This tests whether the event-triggered FL mechanism correctly re-enables uploads after performance degrades — the scenario that best motivates adaptive triggering over periodic.

12. **Adaptive per-agent τ_drift.** Replace the global fixed threshold with a per-agent threshold that tracks each node's personal-best reward (e.g., exponential moving maximum). This removes the hyperparameter and should improve the upload reduction further.

13. **Analyse the "excluded agents don't receive updates" failure mode.** Either prove analytically that excluded agents are guaranteed to remain above τ_drift (possibly because their policy remains near-optimal), or show empirically via long-horizon experiments that they do not degrade when channels shift.

14. **Hardware validation on ESP32.** Measure inference latency, actual RAM usage during training (not just 3 kB weight storage), and real FL transmission energy on physical hardware with an SDR front-end or recorded I/Q captures.

15. **Scale to N > 10.** Report reward and FL energy as a function of N ∈ {10, 20, 50}. This addresses the scalability concern directly and is a standard requirement for FL papers at the journal level.

16. **Report collision rate explicitly.** The reward function penalises collisions, but the collision rate (fraction of time steps where a node senses during H1) is never directly reported. This is a primary PU protection metric in the cognitive radio literature and should appear in Table III.

---

## PART IV — STRUCTURAL AND WRITING ISSUES

- The abstract in the IMAS version and the IEEE version claim different contributions (the IMAS abstract mentions "MAC–PHY Cross-Layer Coupling" as three bullet points, while the IEEE abstract frames four numbered contributions). These should be harmonised.
- The description of the cooperative ROC formula (Eq. 2) as an expectation over γᵢ is correct but the approximation limits are not stated. For Ns = 1000 and γ̄ = −15 dB, the CLT approximation for the energy detector statistic should be validated explicitly or its accuracy bounded.
- Table I is well presented and correct. A second table covering hardware deployment parameters (ESP32 SRAM, inference time, radio module specs) would strengthen the TinyML claim.
- Fig. 1 uses MA-10 smoothing, which is appropriate, but the x-axis shows raw episode numbers while the y-axis reflects smoothed values — the legend should note this to avoid reader confusion about the actual per-episode variance.

---

## SUMMARY TABLE

| Issue | Severity | Required Action |
|-------|----------|----------------|
| Table II unfilled placeholder | **Critical — disqualifying** | Run sensitivity analysis; fill table |
| IMAS vs IEEE numerical inconsistency | **Critical** | Reconcile; document canonical code version |
| 5-seed statistical power insufficient | **Major** | Increase to ≥20 seeds; power analysis |
| EFL = 200 mJ unsupported | **Major** | Protocol derivation in text or footnote |
| Tabular-Q outperforms proposed | **Major** | Add scenario where DQN wins |
| No proper ET-FL baseline | **Major** | Add alternative trigger rule comparison |
| c = 0.01 energy reward ablation missing | **Moderate** | Ablation across c values |
| ΔK significance not tested | **Moderate** | One-sided t-test on K_active asymmetry |
| Missing B2 baseline | **Moderate** | Identify and include or renumber |
| SNR sweep absent | **Moderate** | −20 to −5 dB sweep |
| Non-stationary channel absent | **Moderate** | Drift experiment at episode midpoint |
| Excluded-agent failure mode unanalysed | **Moderate** | Theoretical argument or long-horizon experiment |
| POMDP label imprecise | **Minor** | Reframe as "POMDP approximation" |
| Target network reset after FedAvg | **Minor** | Report TD-error variance around aggregation steps |
| Local P_d at −15 dB not reported | **Minor** | Add single-node detection context |
| Conditional ROC lacks baseline comparison | **Minor** | Overlay periodic FedAvg ROC at its K̄_active|H1 |

---

*This review is based on a close reading of the submitted IEEE manuscript, the IMAS conference abstract, and the complete simulation source code (`federated_spectrum_sensing_ieeefixed.py`). All numerical claims cited here are verifiable directly from those documents.*
