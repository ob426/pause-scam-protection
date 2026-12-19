# PAUSE: human-centred AI against investment scams

**A working prototype of a system that helps a UK bank spot investment-scam payments early, warn customers about the specific trick being used, and send the riskiest cases to a fraud specialist, with every decision explained and logged.**
The AI analyses; people decide. It reads a customer's whole payment history rather than one payment, matches its warning to the likely persuasion tactic, and never lets a model failure block anyone's money.
Built in Python with scikit-learn, from the design in my report for the Human-Centred AI module (MSc Human-Centred AI, University of Exeter).

> **All data in this repository is synthetic and illustrative.** I generated every customer, payment and scam case myself, with assumptions I chose. The numbers below show that the pipeline and its evaluation work end to end. They are **not** evidence of how PAUSE would perform on real payments, and nothing here has been tested with real customers or fraud specialists.

### Key results (synthetic test set: 125,586 payments, 93 scam cases)

| What I measured | Per-transaction model | Sequence model (PAUSE) |
|---|---:|---:|
| Scam payments caught with **8 specialist reviews a day** | 58.1% | **70.0%** |
| Mean lead time (payments still to come when a scam is first flagged) | 2.76 | **3.26** |
| Scams flagged at least 2 payments before the final loss | 62.4% | **84.9%** |
| Recall drop when scams change pattern (limit: 10 pp) | 20.5 pp (fails) | **7.4 pp (passes)** |
| Calibration error (ECE) after calibration | 0.0012 | 0.0012 |

- **Calibration:** isotonic calibration cut the sequence model's ECE from 0.0135 to 0.0012, so a score means the same thing for every group (per-group ECE 0.0009 to 0.0013).
- **Tactic model:** macro-F1 **0.78 at 71% coverage**, which passes my go-live rule (at least 0.6 at 70%) on synthetic cases.
- **Operational load:** 0.56% of genuine payments see any interruption; 85.5% of scam payments reach Pause or Hold; Holds average 4.4 a day but peak at 15, above the capacity of 8.
- **Fairness audit: fails.** Three age groups exceed the 1.25x tolerance on one rate each (worst 1.40x). The run surfaces that for review rather than hiding it ([details](#fairness-audit)).

---

## Contents

[The problem](#the-problem) · [What PAUSE does](#what-pause-does) · [Architecture](#architecture) · [Specialist workbench and audit trail](#specialist-workbench-and-audit-trail) · [Design to prototype](#how-the-prototype-maps-to-the-design) · [Results](#results) · [Deployment realities](#deployment-realities) · [Human-centred design choices](#human-centred-design-choices) · [Limitations](#limitations) · [How to run](#how-to-run) · [Structure](#repository-structure)

## The problem

In authorised push payment (APP) fraud, criminals manipulate people into sending money from their own account. Three facts shaped my design:

- **Investment scams are now the costliest type.** UK Finance's *Annual Fraud Report 2026* puts UK APP losses at £576.4 million in 2025, with investment-scam losses up 40% to £221.5 million, even as impersonation-scam losses fell.
- **Many victims fall outside reimbursement.** The independent evaluation of APP scam policy for the Payment Systems Regulator (Frontier Economics, 2026) found that APP scam payments to cryptocurrency exchanges rose from about £59 million in 2023 to £153 million in 2025. When a victim is told to move money to their own crypto account first, the payment falls outside the reimbursement scheme, so prevention is their only protection.
- **Warnings fail because the victim is already persuaded.** Payments start small and look normal one at a time, and offenders coach victims on how to answer the bank's questions. A generic warning is easy to dismiss.

My figure from the report summarises the gaps in current practice and how PAUSE answers each one:

![Problem context, stakeholders and how PAUSE addresses the gaps](docs/figure1-problem-context.png)

## What PAUSE does

PAUSE (Persuasion-Aware User Support and Escalation) sits inside a bank's payment journey. For each payment it:

1. **Scores risk across the payment sequence.** It looks at the last 90 days of payments as well as the current one, so it can see escalation, new payees and money moving to crypto exchanges.
2. **Infers the likely persuasion tactic** (promised high returns, a false claim to be a regulated broker, a fake profit dashboard, time pressure, or coaching to bypass checks). When it is not confident, it **abstains** and the customer sees a general warning.
3. **Chooses an approved warning** that names the reasons for the flag and gives one concrete action against that tactic, such as "find the firm on the FCA Register yourself and call the number listed there". No text is generated.
4. **Routes the payment to one of four levels.** Proceed, Warn, Pause or Hold, set by the risk score. At Pause the customer answers two questions; their answers can **raise** the level to Hold but can **never lower** it.
5. **Keeps people in charge.** The customer decides at Warn and Pause. A fraud specialist decides at Hold, using a workbench that shows the evidence and asks for their judgement **before** it reveals the AI score.
6. **Logs an audit record** for every decision, and falls back to the bank's simple rules, which never block, if a model fails.

The demo (`python -m pause.demo`) follows one synthetic customer through the story in my Figure 3. I scripted the customer, but the levels are the trained models' own output:

| Week | Payment to "TradeMax" (fictional) | Level | What happens |
|---|---:|---|---|
| 1 | £250 | **Proceed** | Goes through; looks normal on its own |
| 2 | £900 | **Warn** | Tactic-matched warning; customer can continue |
| 3 | £2,500 | **Pause** | "Check the FCA Register" warning, a short wait and two questions. Answers "not sure" and "no" leave it at Pause |
| 4 | £8,000 | **Hold** | Specialist reviews evidence, records a judgement, then sees the score (0.84) and stops the payment |

The interactive version of my mock-up screens is live at **[ob426.github.io/pause-figure](https://ob426.github.io/pause-figure/)**.

![Mock-up screens for one customer whose payments escalate over four weeks](docs/figure3-mockup-screens.png)

## Architecture

My architecture figure from the design report:

![PAUSE architecture](docs/figure2-architecture.png)

And how the prototype's modules connect:

```mermaid
flowchart LR
    subgraph IN["1 · Inputs"]
        P["Payment + 90-day history"]
        D["Device signal: typing speed"]
        A["Answers at Pause"]
    end
    subgraph AI["2 · AI processing"]
        F["features.py<br/>sequence features"]
        R["risk_model.py<br/>calibrated gradient boosting"]
        T["tactics.py<br/>multi-label, abstains"]
        W["warning_library.py<br/>approved messages only"]
    end
    subgraph RT["3 · Router (router.py)"]
        L{"Proceed / Warn /<br/>Pause / Hold"}
        FB["Fallback: bank rules,<br/>never block"]
    end
    subgraph HU["4 · People decide"]
        C["Customer<br/>(Warn, Pause)"]
        S["Specialist workbench<br/>evidence, judgement, then score"]
    end
    subgraph OUT["5 · Outputs"]
        AU["Audit record"]
        O["Outcome, fed back"]
    end
    P --> F --> R --> L
    D --> F
    R -. "Warn or above" .-> T --> W
    A -- "can only raise" --> L
    R -. "model fails" .-> FB --> L
    L --> C
    L --> S
    W --> C
    C --> AU
    S --> AU
    AU --> O
    O -. "retrain, fairness audit" .-> R
```

Group attributes (age band, channel) never enter this flow. They are stored separately and used only by the offline fairness audit.

## Specialist workbench and audit trail

A study my design draws on (Jesus et al., FAccT 2021) found that fraud analysts were *less* accurate when shown a model's score than with the data alone. So the workbench uses **cognitive forcing**, and the order is enforced in code: trying to see the score before recording a judgement raises `CognitiveForcingError`. This is the case file the demo produces at Hold ([`results/example_workbench_case.md`](results/example_workbench_case.md)):

```text
## Case 4471: £8,000 to TradeMax (fictional firm) held (2 h limit)

### 1. The evidence
| Date       | Amount | Payee                     |
| 2026-03-06 |   £250 | TradeMax (fictional firm) |
| 2026-03-13 |   £900 | TradeMax (fictional firm) |
| 2026-03-20 | £2,500 | TradeMax (fictional firm) |
| 2026-03-27 | £8,000 | TradeMax (fictional firm) |
- Likely tactic: false claim to be a regulated broker, promised high returns, fake profit dashboard
- Customer's answers at Pause: can withdraw? not sure · told to keep it secret? no

### 2. Your judgement first
- Judgement: likely scam
- Reason: payments to a new firm are escalating; customer unsure they can withdraw

### 3. AI score, shown after
- 0.84 · high risk · agrees with you        <- a disagreement is logged for reliance review

### 4. Decision
- Stop and report to police
- Contact the customer only by in-app message or the number on the customer's card.
```

Every decision, including those that let a payment through, writes an audit record. Below is a shortened record for the week-3 Pause; all four are in [`results/example_audit_records.json`](results/example_audit_records.json):

```json
{
  "schema_version": "audit-v1",
  "payment_id": "DEMO-PM0058",
  "amount_gbp": 2500.0,
  "model_versions": {"risk": "risk-sequence-gbm-v0.1", "tactic": "tactic-gbm-v0.1",
                     "tactic_model_live": true, "warnings": "warnings-v0.1", "fallback_rules": null},
  "risk_score": 0.3636,
  "thresholds": {"warn": 0.05, "pause": 0.25, "hold": 0.6},
  "level_from_score": "Pause",
  "answers": {"can_withdraw": "not_sure", "told_to_keep_secret": "no"},
  "answer_effect": null,
  "final_level": "Pause",
  "decided_by": "customer",
  "tactic_inference": {"abstained": false, "tactics": ["false_broker", "high_returns", "fake_dashboard"], "confidence": 0.656},
  "warning_id": "W-FALSE-BROKER",
  "reasons_shown": ["This payee was only added recently", "Signs of: false claim to be a regulated broker"],
  "fallback_used": false,
  "data_note": "SYNTHETIC prototype decision; not a real customer or payment"
}
```

The record keeps the model versions, thresholds, the score, the level the score set, how the answers changed it, who decides, and whether a fallback was used. That is what a model-risk reviewer or complaints handler would need to reconstruct a decision. Customers see the reasons and the action, never the score or the thresholds, so that offenders cannot learn which signals to avoid.

## How the prototype maps to the design

| Design component (report §3.1–3.5) | Prototype | Notes |
|---|---|---|
| Inputs: payment, 90-day history, typing speed, answers | `pause/data.py` | Seeded generator. Genuine customers include hard negatives: deposit-then-balance payments, new investors and escalating crypto buyers |
| Data and consent layer: no protected traits in models | `features.py`, `system.py` | Age band and channel exist only in the customer table, for auditing; tests check they never reach features or audit records |
| Risk model (RNN, with SHAP explanations) | `risk_model.py` | **Gradient boosting over engineered sequence features** (see below). Class-weighted, isotonic calibration on held-out customers, local attributions by occlusion |
| Tactic model: gradient-boosted, multi-label, abstains | `tactics.py` | One classifier per tactic; abstains when any tactic call is uncertain; threshold set for 70% coverage on validation cases |
| Go-live rule: macro-F1 ≥ 0.6 at 70% coverage, kappa > 0.6 | `evaluate.py`, `demo.py` | If the rule fails, `tactic_model_live=False` and every warning is general |
| Warning engine: approved library, reasons plus one action | `warning_library.py` | One warning per tactic plus a general one; layout varies to reduce habituation |
| Router: four levels; answers raise, never lower; fallback | `router.py`, `system.py` | Fallback rules can only Warn |
| Specialist workbench: evidence, judgement, then score | `workbench.py` | Order enforced; disagreements logged |
| Audit record per decision | `system.py` | Fixed schema (`AUDIT_FIELDS`), tested |
| Stage 1 evaluation | `evaluate.py`, `metrics.py` | Recall at capacity, lead time, ECE, robustness, fairness ratio, macro-F1 at coverage |

**Why gradient boosting and not an RNN?** My design proposes a recurrent network but says it must beat "a more interpretable gradient-boosted baseline" to justify its opacity. I built that baseline first: gradient boosting over features that summarise the sequence (escalation slope, payee novelty, spend to new payees in 30 days, crypto and investment share, and so on). Without real data there is no honest way to show an RNN beating it, and this model's features map directly onto the reasons a customer or specialist is shown. The engineered features also make the per-transaction vs sequence comparison clean: same algorithm, different view of the data.

## Results

Run with `python -m pause.evaluate` (about 45 seconds). It writes every number below to [`results/metrics.json`](results/metrics.json). Setup: 10,000 synthetic customers split 60/20/20 by customer into train, calibration and test; test set of 1,984 customers, 125,586 payments and 516 scam payments in 93 cases. To keep training feasible, the scam rate is set far higher than in reality.

### Recall at a fixed specialist capacity

The design's key constraint is that specialists can only review so many payments a day. I let each model flag its top 8 payments a day, about 0.6% of the test population's daily payments.

![Recall against daily specialist capacity](figures/01_recall_vs_capacity.png)

| Model | Recall at 8/day | Precision at 8/day | Average precision | Scam cases ever flagged |
|---|---:|---:|---:|---:|
| Per-transaction, gradient boosting | 0.581 | 0.417 | 0.639 | 93.5% |
| Sequence features, logistic regression | 0.471 | 0.338 | 0.483 | 90.3% |
| **Sequence features, gradient boosting** | **0.700** | **0.501** | **0.885** | **98.9%** |

Logistic regression on the same sequence features does worse than the per-transaction gradient-boosted model, which suggests that the interactions between features matter, not just having the features.

### Lead time

Catching a scam at the final payment is too late. Lead time counts how many scam payments are still to come when a case is first flagged.

![Lead time distribution](figures/02_lead_time.png)

The sequence model flags scams earlier: a mean of 3.26 payments ahead of the final loss against 2.76, and 84.9% of cases at least two payments ahead against 62.4%.

### Calibration

Class weighting makes raw scores overstate risk. Isotonic calibration on separate customers fixes this, so a router threshold of 0.6 means roughly a 60% scam rate.

![Reliability diagram](figures/03_calibration.png)

### Tactic model

On 600 held-out synthetic cases, the abstention threshold chosen on validation answers 71% of test cases with macro-F1 0.78 (0.76 if it answered everything). Per-tactic F1 ranges from 0.66 (coaching) to 0.98 (time pressure). The specialist-agreement half of the rule uses simulated labellers with 7% random disagreement, so the kappas (0.64 to 0.79) only reflect that assumption. **On real cases this model is unproven**, and the design keeps all warnings general until it passes.

![Macro-F1 against coverage](figures/04_tactic_coverage.png)

### Robustness to a change in scam pattern

The design requires recall at capacity to fall by no more than 10 percentage points when tactics shift. I generated a second population whose scams escalate far less steeply (5 to 10 times rather than 15 to 45), with longer gaps, mostly through crypto exchanges and with lower receiving-account risk:

| Model | Standard | Shifted | Drop |
|---|---:|---:|---:|
| Per-transaction GBM | 0.581 | 0.376 | 20.5 pp (fails) |
| Sequence logistic | 0.471 | 0.228 | 24.3 pp (fails) |
| **Sequence GBM** | 0.700 | 0.626 | **7.4 pp (passes)** |

### Fairness audit

Following the design, each group's rates on genuine payments must be no more than 1.25 times those of the best-served group. *Friction* is any interruption (Warn or above); *false positives* are delays (Pause or Hold).

![Fairness audit ratios](figures/05_fairness_audit.png)

| Group | Friction ratio | False-positive ratio | Genuine payments delayed |
|---|---:|---:|---:|
| Age 18–34 | 1.16 | **1.40** | 50 |
| Age 35–54 | **1.32** | 1.19 | 47 |
| Age 55–74 | 1.20 | **1.36** | 38 |
| Age 75+ | 1.00 | 1.00 | 7 |
| App | 1.01 | 1.00 | 106 |
| Web | 1.00 | 1.21 | 36 |

**The audit fails.** In this synthetic population the oldest group is the best-served, because I gave younger customers more genuine investing and crypto activity, which the model finds harder to tell apart from scams. The audit is doing its job: it surfaces a disparity that a bank would have to investigate before a pilot. Two cautions: the false-positive ratios rest on small counts (7 to 50 delayed payments per group), so they are noisy; and because the groups are synthetic, the specific pattern means nothing for real customers. Calibration is close across groups (per-group ECE 0.0009 to 0.0013), which is the property the design prioritises; equal error rates are treated as a diagnostic, since the two usually conflict when scam rates differ.

## Deployment realities

The prototype is built around the operational constraints in my design, not just model accuracy:

- **Specialist capacity is the binding constraint.** Every model is compared at a fixed review budget (8 a day here), because that is how a fraud operation runs. With the router's thresholds, Holds average 4.4 a day but peak at 15. In a real deployment the Hold threshold would be governed against staffing; my report estimates that holding 1 in 10,000 of 50 million monthly payments for 30 minutes each needs about 17 full-time specialists.
- **Fail safe, not fail closed.** If the risk model errors, times out or returns an invalid score, PAUSE falls back to the bank's existing rules, which can warn but never block, and the audit record says so. If the tactic model fails, the customer gets the general warning. Both paths are tested.
- **Audit everything.** Every decision records model versions, thresholds, score, answers and who decided, so that decisions can be reconstructed for complaints, model-risk validation and monthly fairness reviews.
- **Fairness monitoring is part of the pipeline,** not an afterthought: the same script that reports recall also reports group ratios and fails loudly.
- **Shadow testing before a pilot.** The design starts with PAUSE scoring live payments without acting, to check workload and false-alarm estimates against reality. That is the natural next step for this code: point `evaluate.py` at real, time-split historical data and compare its capacity and fairness numbers with the synthetic ones.
- **Go-live gates.** The tactic model only drives warnings if it passes its pre-set rule; otherwise the system still runs with general warnings.

## Human-centred design choices

- **AI analyses, people decide.** Beyond Proceed, a person always makes the call: the customer at Warn and Pause, a specialist at Hold.
- **Specific, actionable explanations.** The customer sees up to two plain-English reasons and one check they can do alone, not a score. Wording is direct, because victims have read hedged official messages as reassurance.
- **Answers raise, never lower.** Offenders coach victims; in Santander's Facebook Marketplace scheme, 263 of 439 targeted customers changed their answers to get past a block. So answers can only add caution.
- **Calibrated trust.** Scores are calibrated, the tactic model abstains rather than guessing, and specialists judge before they see the score.
- **No generated text.** Warnings come from a fixed, approvable library and cannot invent claims.
- **Varied appearance.** The same warning rotates its layout, to slow habituation.
- **Hard blocking rejected.** It removes autonomy and puts the whole cost of false alarms on genuine customers.

## Limitations

- **Synthetic data only.** Every distribution, including how separable scams are, reflects my assumptions. The scam rate is far higher than in reality. Real results would be lower and messier, so the numbers here should not be quoted as performance.
- **No real users.** The warnings, the Pause questions and the workbench have not been tested with customers, scam victims or fraud specialists. My design's Stage 2 user studies and Stage 3 field pilot are where those claims would be tested.
- **The tactic model is unproven.** Its labels come from my own generator and its specialist agreement is simulated. The closest published work, on scam text, had mixed results.
- **Customer split, not time split.** The design calls for time-split historical data; with one synthetic 90-day window I split by customer instead.
- **Explanations are approximate.** Attributions come from a simple occlusion method on the uncalibrated model's log-odds. They rank features sensibly but are not an exact decomposition, and the design calls for checking them against specialist judgement.
- **Not modelled:** live-call signals, trusted contacts, accessibility formats, the random control sample needed to avoid feedback loops, and the effect of an intervention on later payments.

## How to run

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python -m pytest              # 62 tests
python -m pause.evaluate      # Stage 1 evaluation -> results/metrics.json, figures/*.png
python -m pause.demo          # four-week walkthrough -> results/demo_transcript.txt
```

Everything is seeded, so repeated runs give the same numbers.

## Repository structure

```text
pause-scam-protection/
├── pause/
│   ├── data.py              # seeded synthetic generator (payments, customers, scam cases)
│   ├── features.py          # per-transaction and sequence features; approved reason phrases
│   ├── risk_model.py        # class-weighted GBM / logistic, isotonic calibration, local attributions
│   ├── tactics.py           # multi-label tactic model with abstention and go-live constants
│   ├── warning_library.py   # approved warnings: reasons + one action, layout variants
│   ├── router.py            # Proceed / Warn / Pause / Hold, answers, fallback rules
│   ├── system.py            # end-to-end decision pipeline and audit records
│   ├── workbench.py         # specialist workbench with enforced cognitive forcing
│   ├── metrics.py           # ECE, recall at capacity, lead time, fairness ratios, macro-F1 at coverage
│   ├── train.py             # dataset build and model training
│   ├── evaluate.py          # Stage 1 evaluation script
│   ├── demo.py              # four-week CLI walkthrough
│   └── plotting.py          # shared figure style
├── tests/                   # pytest suite
├── results/                 # metrics.json, demo transcript, example audit records and case file
├── figures/                 # evaluation figures
├── docs/                    # figures from my design report
├── requirements.txt
└── LICENSE
```

## Credits

Based on my design report for the Human-Centred AI module, *PAUSE: A Persuasion-Aware, Human-Centred AI System for Protecting Bank Customers from Investment Scams* (MSc Human-Centred AI, University of Exeter). The figures in `docs/` are my own, from that report. The code, synthetic data and evaluation here are a prototype of that design.

MIT licence. Olivia Bevan, 2026.
