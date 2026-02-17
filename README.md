# Containerized ML Pipeline with Automated Model Selection & Serving

## Overview

This project implements a fully containerized machine learning workflow
that:

-   Generates simulation data\
-   Trains multiple models automatically\
-   Selects the best model using a configurable decision framework\
-   Versions artifacts with metadata\
-   Deploys the selected model as a live API\
-   Runs reproducibly with a single command

The system demonstrates an end-to-end production-style ML lifecycle
rather than a notebook-based experiment.

------------------------------------------------------------------------

## Architecture

Data → Training → Selection → Versioning → API Serving

------------------------------------------------------------------------

## Key Features

### Reproducible ML Pipeline

-   Config-driven workflow
-   Deterministic dataset generation
-   Automated training & evaluation

### Model Governance

-   Versioned model artifacts
-   Metadata logged with metrics & config
-   Transparent selection criteria

### Deployment-Ready Architecture

-   Training and serving separated into services
-   Dockerized environments
-   Single-command orchestration with Docker Compose

### Observability

-   Structured logging
-   Metrics endpoint exposing model info
-   Deterministic outputs for debugging

------------------------------------------------------------------------

## Tech Stack

-   Python / scikit-learn
-   FastAPI
-   Docker & Docker Compose
-   YAML configuration
-   Joblib model persistence

------------------------------------------------------------------------

## Running the System

### Prerequisites

-   Docker Desktop installed

### Start everything

``` bash
docker compose up --build
```

------------------------------------------------------------------------

## Testing the API

Open:

http://localhost:8000/docs

Example request:

``` json
{
  "Temp": 700,
  "Pressure": 150
}
```

------------------------------------------------------------------------

## Metrics Endpoint

    GET /metrics

Returns model version, metrics, timestamp, and config used.

------------------------------------------------------------------------

## Project Structure

    api/                 # FastAPI serving service
    scripts/             # training, selection, data logic
    models/              # generated artifacts (runtime)
    logs/                # runtime logs
    data/                # generated datasets
    docker-compose.yml   # orchestration
    config.yaml          # experiment configuration

------------------------------------------------------------------------

## Design Goals

This project focuses on production-minded ML engineering:

-   reproducibility\
-   lifecycle awareness\
-   deployment readiness\
-   architecture thinking

------------------------------------------------------------------------

## Future Extensions

-   experiment history database\
-   drift monitoring\
-   scheduled retraining

------------------------------------------------------------------------

MIT License
