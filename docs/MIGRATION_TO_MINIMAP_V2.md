# Migration To Minimap Encoding V2

## Issue

This migration is tracked by GH-16.

## Pre-Migration State

The pre-migration tag is:

```text
pre-minimap-encoding-v2
```

The previous encoding used:

- red = velocity;
- green = altitude;
- blue = azimuth;
- stroke width = pressure.

## Target State

Minimap Encoding V2 uses:

- red = pressure;
- green = altitude;
- blue = azimuth;
- stroke width = inverse log speed.

## Artifact Policy

Generated artifacts from earlier rounds are backed up when required, inventoried, and rebuilt for V2. Raw PaHaW files under `dataset/PaHaW/` are never modified.

## Active Modeling Scope

Active classification and analysis code must be minimap-only. Direct `.svc` dynamic features, demographic covariates, clinical variables, and dynamic/minimap fusion are outside the current scope.
