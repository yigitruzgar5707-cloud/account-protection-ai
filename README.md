[Türkçe sürüm için tıklayın → README.tr.md](README.tr.md)

# Account Protection AI: Tiered Fraud and Account-Takeover Detection (Research Prototype)

A machine-learning prototype that scores financial transactions and login sessions in real time and produces a **tiered, human-supervised** defensive decision: *allow*, *step-up verification*, or *freeze + human review*.

> **Disclaimer:** This is a **research prototype**, not a production system. Real deployment would require an independent security audit, regulatory compliance (e.g. KVKK/GDPR, banking regulation) and a human review team. The account-takeover (ATO) part runs on **simulated data** and does not measure real-world performance.

## Design decisions (and why)

The original idea was to "automatically change the password during an attack and push the new password to the user". Analysis showed this is unsafe, so the design was changed:

| Original idea | Problem | Design used here |
|---|---|---|
| Auto-change the password | An attacker could trigger it on purpose and lock legitimate users out | **Tiered** response; access is restored through identity verification |
| Send the new password by notification | If the phone/e-mail is compromised, the password goes to the attacker | A password is **never sent**; the user sets their own |
| System locks itself down | Mass lockout is a denial-of-service gift to the attacker | During an attack wave only **risky sessions** get stricter; nobody is blanket-locked |
| Fully automatic decisions | False alarms are costly | **Human review** for the highest-risk tier |

## How it works

```
Transaction features ──► 3-model ensemble ──► score ──► calibration ──► fraud probability ─┐
(GB, RF, ExtraTrees)                                                                      ├─► combined risk ──► cost-based decision
Login/session signals ──► ATO model ───────────────────────────────────────────────────────┘
                                                                                           │
Attack-wave monitor (10-min window) ──► system-level "wave mode" (tiers get stricter) ◄───┘
```

**Decision rule (decision theory):** for each transaction the expected benefit of an action is `P(fraud) × amount × block_probability − P(legit) × friction_cost`; the action with the highest expected benefit is chosen. Large transactions therefore trigger action at lower suspicion, tiny low-risk ones are left alone.

## Data

- **Transactions (real):** [Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions, 492 frauds (0.173%). Columns are anonymised (V1-V28). **The data is not included in this repository.**
- **Login/session data (SIMULATED):** real login data is private to banks and online services. 12 signals (failed passwords, new device, impossible-travel speed, IP reputation, ...) were simulated; 35% of simulated attackers are "stealthy" and behave like normal users.

## Evaluation protocol

- **Time-based split:** train = first 60%, validation = next 20%, test = most recent 20% (predicting the future from the past).
- Thresholds and calibration are fitted **only on validation**; the test set is used only for measurement.
- Primary metric: **PR-AUC** (accuracy is misleading when 99.8% of rows are legitimate).
- The test set contains only **75 frauds**, so 95% bootstrap confidence intervals are reported.

## Results (real data, test set)

### Models

| Model | PR-AUC | 95% interval |
|---|---|---|
| Gradient Boosting | 0.780 | 0.697 - 0.876 |
| Random Forest | 0.813 | 0.725 - 0.901 |
| Extra Trees | 0.802 | n/a |
| Isolation Forest (unsupervised) | 0.033 | n/a |
| **Ensemble (equal weights GB+RF+ET)** | **0.809** | **0.731 - 0.896** |

The intervals overlap almost completely, so **no model is claimed to be better than another**. A safeguard automatically falls back to equal ensemble weights when the "best" weights do not clearly beat them on validation (here 0.776 vs 0.771). The unsupervised model was useless on this data and received weight 0. For reference, the same Gradient Boosting model with a random split scores 0.801.

**Calibration:** isotonic regression was selected by 5-fold cross-validation on the validation set (test log-loss 0.00243, vs 0.00277 for plain Platt scaling). In the highest-risk bucket (top 0.15% of transactions) predicted and observed fraud rates match (69.4% vs 69.4%). Middle buckets contain only a handful of frauds and should not be over-interpreted.

### Tiered decisions (cost-based)

| Tier | Transactions | Frauds | Precision |
|---|---|---|---|
| Allow | 56,615 | 15 | - |
| Step-up verification | 289 | 6 | 2.1% |
| Freeze + human review | 58 | 54 | 93.1% |

- Frauds acted on: **60 / 75 (80.0%)**; missed: 15 (total amount 2,398, about 31% of all fraud value).
- Unnecessary step-ups: 283 legitimate transactions | false freezes: **4**.
- Estimated prevented loss 5,129, intervention cost 343, **net 4,786**, versus 1,607 for the earlier budget-based tiers under the same assumptions.

> Cost and block-rate values are **assumptions** (editable in the `AYARLAR` block of the script). Under these assumptions the step-up tier is roughly break-even; almost all of the value comes from the freeze tier.

![Transaction results](results/grafik_islem.png)

### Robustness tests

**Rolling-origin evaluation** (4 consecutive time slices, each tested with a model trained only on earlier data):

| Slice | Transactions | Frauds | PR-AUC (retrained) | PR-AUC (trained once) |
|---|---|---|---|---|
| 1 | 35,601 | 94 | 0.795 | 0.795 |
| 2 | 35,601 | 35 | 0.746 | 0.737 |
| 3 | 35,601 | 56 | 0.841 | 0.812 |
| 4 | 35,601 | 38 | 0.734 | 0.724 |
| **Mean ± std** | | | **0.779 ± 0.042** | **0.767 ± 0.037** |

Retraining helped in every slice (small but consistent). Feature drift (PSI, first 50% vs last 12.5%): V14 0.073, V4 **0.250**, V12 0.094, V17 0.070, V7 0.162 (above 0.25 is considered large), so drift monitoring and periodic retraining are needed.

**Evasion stress test** (model and thresholds fixed; only the test-set frauds are modified):

| Scenario | Frauds caught | Fraud amount passing |
|---|---|---|
| No change | 80.0% | 31.0% |
| Mimicry, alpha = 0.3 | 81.3% | 31.4% |
| Mimicry, alpha = 0.5 | 69.3% | 35.4% |
| Mimicry, alpha = 0.7 | 36.0% | 56.5% |
| Amount splitting (k = 2...20) | 81.3% - 82.7% | about 31% |

The system tolerates mild mimicry, degrades at alpha = 0.5 and breaks at 0.7. Amount splitting has no effect here because the per-transaction model barely uses the amount; the proper defence against splitting is account-level velocity features, which this dataset cannot provide. Mimicry here is a simple linear shift of anonymised features, so it measures model sensitivity, not real attacker capability.

**Failure policy** (main model unavailable for a random 30% of test transactions = 17,127 transactions, 21 frauds):

| Policy | Frauds caught | Legitimate customers disturbed | Net |
|---|---|---|---|
| Main model (no outage, reference) | 18 / 21 | 87 (0.5%) | 3,262 |
| Fail-open (allow all) | 0 / 21 | 0 | 0 |
| Fail-closed (verify all) | 21 / 21 | 17,106 (100%) | -13,456 |
| Large-amount rule (>= 1127) | 1 / 21 | 119 (0.7%) | 1,085 |
| **Backup model** (logistic regression, 8 features, PR-AUC 0.691) | 18 / 21 | 90 (0.5%) | 2,904 |

A simple backup model retains most of the value during an outage. Only 21 frauds fall in the outage window, so the numbers are indicative.

![Robustness](results/grafik_dayaniklilik.png)

### Account takeover + system-level kill switch (SIMULATION)

- ATO model PR-AUC (simulated data): 0.880. Combining login and transaction scores: simple formula 0.891, **learned combination 0.942**.
- Combined tiers: 189 / 193 simulated attack sessions acted on (97.9%); freeze tier 143 attacks out of 149 sessions (96.0%).
- Attack-wave simulation (149 attack sessions): blocked **89.8% without vs 94.3% with** the wave mode. Cost: 2 extra legitimate sessions frozen during the wave (4 vs 1 over the whole day).

![ATO and kill switch](results/grafik_ato_killswitch.png)

> These numbers show the architecture works as designed. The signal ranking depends on how the simulator was written and is not a real-world finding.

## Explainability

Every decision comes with its top-3 reasons (feature neutralisation). For ATO sessions the output is human-readable, e.g. *"transfer shortly after login; poor-reputation IP address; impossible travel speed"*. For card transactions the reasons are anonymised feature codes (V14 dominates), which need a non-anonymised dataset to become customer-readable.

## Known limitations

1. Only 75 frauds in the test set: differences between models are within noise.
2. The dataset is from 2013, covers two days and European cardholders; it does not represent current fraud patterns.
3. Features are anonymised; account/card-level history (velocity, personal spending habits) cannot be built, and it is the real defence against splitting attacks.
4. The ATO module is simulated and unvalidated on real login data.
5. Cost and block-rate numbers are assumptions.
6. The evasion tests are simple (mimicry, splitting); they are not a full adversary model.
7. Real deployment needs an independent security audit, privacy/regulatory compliance, human review processes and continuous monitoring.
8. Code comments and console output are currently in Turkish (an English version is planned).

## How to run

1. Open a new notebook on [Kaggle](https://www.kaggle.com/code/yigitruzgardilek/account-protection-ai-v5).
2. **Add Input** → search "Credit Card Fraud Detection" (mlg-ulb).
3. Paste the contents of `fraud_detection_v5.py` into a cell and run it (about 2-3 minutes, no GPU).
4. Outputs (charts and `rapor_v5.txt`) are written to `/kaggle/working`.

If the dataset is missing, the script generates same-shaped synthetic data and clearly says so.

## Roadmap

- Account/card-level behavioural features (velocity, deviation from personal norm) on a dataset with account identifiers
- Benchmark the login module on a large public login dataset instead of simulated data
- Cost-sensitivity analysis (how decisions change when the cost assumptions change)
- Interactive demo, English code/comments, packaging and tests
- Drift-triggered retraining and an analyst feedback loop

## Citation

Transaction data: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE SSCI, 2015. Collected by Worldline and the ULB Machine Learning Group.

## License

MIT (see `LICENSE`).
