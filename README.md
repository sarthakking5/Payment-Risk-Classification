<div align="center">

# 💳 Payment Risk Classification with Machine Learning

**Predicting how late an overdue vehicle finance customer will pay,<br>so that collection teams contact the right people first.**

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-EC6B23?style=flat-square">
  <img alt="PySpark" src="https://img.shields.io/badge/PySpark-E25A1C?style=flat-square&logo=apachespark&logoColor=white">
  <img alt="MLflow" src="https://img.shields.io/badge/MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white">
  <img alt="Databricks" src="https://img.shields.io/badge/Databricks-FF3621?style=flat-square&logo=databricks&logoColor=white">
  <img alt="Azure" src="https://img.shields.io/badge/Azure-0078D4?style=flat-square">
  <img alt="Power BI" src="https://img.shields.io/badge/Power%20BI-B8860B?style=flat-square">
</p>

[Problem](#the-problem) · [Approach](#approach) · [Data](#data-preparation) · [Features](#feature-engineering) · [Modeling](#modeling) · [Results](#results) · [Deployment](#deployment) · [Limitations](#limitations) · [Next time](#what-id-do-differently) · [Learnings](#what-i-learned)

</div>

---

I worked on this end-to-end solution in the vehicle finance industry, covering data preparation, feature engineering, modeling, deployment and reporting.

| 🎯 Accuracy | 🟢 Low-risk customers identified | 📉 Log loss |
|:---:|:---:|:---:|
| **76.7%** across three classes | **87%** | **0.591** |

> [!NOTE]
> This is a write-up only. The code and data are confidential, and identifying details have been left out.

## The problem

When a customer misses a payment, a lender has to decide how to respond. The existing process treated all overdue customers alike: automated reminders, then repeated calls from an external agency, then formal letters.

That is costly, because many customers pay within days without any contact. It also means that customers who are likely to stay overdue do not get attention early enough. The goal was to predict, shortly after a missed payment, how late each customer would pay.

## Approach

I framed this as a classification problem with three risk classes, based on how many days late the payment arrives:

| Class | Payment delay | Intended response |
|---|---|---|
| 🟢 **Low risk** | Less than 15 days | Allow more time and avoid unnecessary calls |
| 🟡 **Medium risk** | 15 to 30 days | Follow up |
| 🔴 **High risk** | More than 30 days | Prioritize early contact |

```mermaid
flowchart LR
    A[Contract, customer and<br/>payment data] --> B[Cleaning]
    B --> C[Feature<br/>engineering]
    C --> D[XGBoost<br/>classifier]
    D --> E[Daily risk<br/>class]
    E --> F[Dashboard for<br/>collection teams]

    classDef data fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef model fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    classDef output fill:#dcfce7,stroke:#16a34a,color:#14532d
    class A,B,C data
    class D model
    class E,F output
```

## Data preparation

### Sources

I combined contract terms, repayment plans, payments, overdue amounts and customer profiles into a payment history for each contract. Records of past customer contact were also available, but I left them out because they were incomplete and unreliable.

### Reusable cleaning

I built one modular cleaning component with three modes: training, daily scoring and reporting. Sharing the logic kept the data consistent between training and live predictions.

### Preventing data leakage

- Columns that would not be known at prediction time were removed or cut off at the prediction date.
- The most recent month was excluded from training, because its 30-day outcomes were not yet known.

### Selecting relevant cases

The model is only used for customers who have already missed a due date, so installments paid on time were excluded from training.

## Feature engineering

Most features describe past payment behavior, measured in days past due (DPD).

| Feature | What it captures |
|---|---|
| **Recent DPD** | How late each of the previous payments was, capped so that extreme delays do not dominate |
| **Average DPD** | Payment behavior over 3, 6 and 12 months |
| **Number of late payments** | How often the customer was at least 15 or 30 days late in recent months |
| **Time since last late payment** | How recently the customer was seriously late |
| **Contract details** | Duration, interest rate, installment number, amount due and amount financed |
| **Customer profile** | Industry and whether there is a co-borrower |

**Missing history is not the same as good history.** A new customer has no payment record, while a reliable customer has a clean one. I gave these cases different values so that the model could tell them apart.

Rare categories were grouped together, categorical features were binary or one-hot encoded, and missing numeric values were imputed. All of this ran in a single pipeline with the model.

## Modeling

### Time-based split

I trained on older installments and evaluated on later ones, instead of splitting at random. This matches how the model is used: learning from the past to predict the future.

### Class imbalance

About 55% of the training cases were low risk, 24% medium and 21% high. I used class weights to give the smaller classes more influence, which avoids duplicating or discarding data.

### Model selection

I compared four models on log loss, which measures the quality of the predicted probabilities. Lower is better.

| Model | Log loss before tuning |
|---|:---:|
| Logistic regression | 1.10 |
| Decision tree | 0.95 |
| Random forest | 0.85 |
| **XGBoost** | **0.75** |

For reference, always predicting the class frequencies gives about 0.995.

### Tuning and tracking

I tuned XGBoost using Bayesian optimization with the Tree-structured Parzen Estimator, running trials in parallel. Early stopping ended training when the validation log loss had not improved for 50 rounds. Parameters and metrics were logged in MLflow, including the gap between training and validation scores to monitor overfitting.

## Results

| Metric | Score |
|---|:---:|
| Accuracy | 0.767 |
| Macro precision | 0.695 |
| Macro recall | 0.691 |
| Macro F1 | 0.693 |
| Log loss | 0.591 |

Always predicting low risk would give an accuracy of about 60% on the same test data.

The rows below show where customers in each actual class ended up. Rows may not add up to exactly 100% because of rounding.

| Actual class | Predicted low | Predicted medium | Predicted high |
|---|:---:|:---:|:---:|
| 🟢 **Low** | **87%** | 9% | 4% |
| 🟡 **Medium** | 23% | **64%** | 14% |
| 🔴 **High** | 14% | 29% | **57%** |

- **Low-risk customers are identified well.** This supports the main use: reducing unnecessary contact.
- **Medium and high risk are harder to separate.** Many errors fall around the 30-day boundary.
- **Some high-risk customers are missed.** About 14% are predicted as low risk, which is the most costly type of error.

The number of late payments in the last three months was the strongest predictor, followed by the same count over six months.

## Deployment

- **Daily scoring:** the pipeline scores customers whose payment is still missing three days after the due date. The short wait allows for payments delayed by weekends, holidays or data updates.
- **Model promotion:** a new model replaces the live one only if it performs better in staging. Versions are managed in the MLflow registry, so changes can be rolled back.
- **Monitoring:** performance is tracked over time, and the model is retrained if it drifts.
- **Dashboard:** a daily Power BI report shows the predicted classes, the amounts at risk and predictions against actual outcomes.

The main chart in the dashboard is a burndown chart. For each risk class, it shows the share of contracts still unpaid over the 30 days after the due date. If the model works, low-risk contracts are paid off fastest and high-risk contracts slowest, which stakeholders can check without knowing the model's metrics.

## Limitations

- **Boundary cases.** A payment 29 days late and one 31 days late are nearly identical, but fall into different classes.
- **Internal data only.** The model has no credit bureau data or economic indicators.
- **Fixed predictions.** Each missed payment is scored once, so later contact with the customer does not update the risk class.
- **Data timeliness.** Late or inconsistent data updates affect the daily predictions.

## What I'd do differently

- **Train on exactly the cases that get scored.** Training included every late payment, but live scoring starts three days after the due date. Leaving out customers who pay within those first days would match real use more closely.
- **Use the predicted probabilities, not only the class.** Ranking customers by risk would let teams work down a list and choose cut-offs based on the cost of a call and the cost of missing a high-risk customer.
- **Check calibration directly.** Class weights can distort predicted probabilities, so I would verify them with calibration curves before using them in decisions.
- **Use the order of the classes.** Mistaking high risk for low is worse than mistaking it for medium. An ordinal model, or predicting the days late directly, would reflect that.
- **Measure the business effect.** A controlled comparison with the previous process would show how much the model reduces calls and speeds up payment.

## What I learned

> [!TIP]
> **Recent behavior says the most.** Simple counts of recent late payments were more useful to the model than contract details.

- **Evaluation should match real use.** Splitting by time and checking for leakage matter more than small gains from tuning.
- **Overall accuracy hides important errors.** Looking at each class showed where the model can be trusted and where it cannot.
- **A model needs a clear way to be used.** The daily pipeline and burndown chart made the predictions usable for people outside data science.
