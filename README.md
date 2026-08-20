<div align="center">

# ⚡ AutoPilotML Engine

**Autonomous, Lightweight, Zero-Config AutoML & Micro-Deployment Suite**

[![PyPI Version](https://img.shields.io/badge/pypi-v0.1.0-blue.svg)](https://pypi.org/)
[![Python Versions](https://img.shields.io/badge/python-3.8%20%7C%203.9%20%7C%203.10%20%7C%203.11-brightgreen.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Build Status](https://img.shields.io/badge/build-passing-success.svg)](#)
[![Package Size](https://img.shields.io/badge/size-%3C150MB-informational.svg)](#)

<p align="center">
  <a href="#key-features">Key Features</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#installation">Installation</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#benchmark--positioning">Benchmark</a> •
  <a href="#export--verification">Export & Verification</a>
</p>

</div>

---

## 📌 Overview

**AutoPilotML** is a lightweight, zero-bloat AutoML engine designed for developers who need end-to-end model building without heavy multi-gigabyte dependencies. From direct web scraping and deterministic feature synthesis to Bayesian hyperparameter search and holdout validation, AutoPilotML executes the entire pipeline in **3 lines of Python** and exports an immediately verifiable production bundle.

---

## ✨ Key Features

- 🌐 **Autonomous Ingestion (`AutoWebIngest`):** Point directly to local CSVs, remote JSON/CSV endpoints, or live HTML web tables.
- 📐 **Deterministic Feature Synthesis:** Automatic discovery of non-linear interaction terms, cross-products, and robust ratios without compute-heavy LLMs.
- 🧠 **Bayesian Hyperparameter Search:** Multi-model exploration (XGBoost, Random Forest, ExtraTrees, KNN, MLP Neural Nets, Logistic/Ridge) via Optuna TPE with cross-validation.
- 🛡️ **Leakage-Free Validation:** Strict 80/20 train-test holdout partitioning with full preprocessor state encapsulation.
- 📦 **One-Click Deployable Artifacts:** Auto-generates a clean production bundle containing `model.pkl`, `test_holdout.csv`, `audit_metrics.json`, and an executable `verify.py` sanity harness.

---

## 🏗️ Architecture

```text
[Input: Raw CSV / Web URL] 
           │
           ▼
 ┌───────────────────┐
 │   AutoWebIngest   │  ◄── Automatic HTML Table & Endpoint Parsing
 └─────────┬─────────┘
           ▼
 ┌───────────────────┐
 │ Feature Synthesis │  ◄── Imputation, Interaction Terms & Robust Scaling
 └─────────┬─────────┘
           ▼
 ┌───────────────────┐
 │  Optuna TPE Loop  │  ◄── Evaluates: XGBoost, RF, ExtraTrees, KNN, MLP
 └─────────┬─────────┘
           ▼
 ┌───────────────────┐
 │ Holdout Audit     │  ◄── Evaluates Accuracy, F1, Precision, Recall / RMSE
 └─────────┬─────────┘
           ▼
 ┌───────────────────┐
 │ Production Bundle │  ◄── Outputs: model.pkl + test_holdout.csv + verify.py
 └───────────────────┘