# Rebuilding The Project

Use the canonical rebuild command:

```bash
python -u scripts/rebuild_project.py --dataset-root dataset/PaHaW --output-root outputs --device cuda --batch-size 64 --clean --generate --validate --build-pages --stream-logs --resume
```

The rebuild performs:

1. generated artifact cleanup from the explicit deletion manifest;
2. Minimap Encoding V2 generation;
3. minimap validation and visual examples;
4. static GitHub Pages rebuild;
5. final manifest creation.

The main log is:

```text
outputs/logs/minimap_v2/rebuild.log
```

The final manifest is:

```text
outputs/manifests/minimap_v2/final_rebuild_manifest.json
```
