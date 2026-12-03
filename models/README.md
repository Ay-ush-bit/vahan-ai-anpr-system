# Model Weights Directory

Place trained or baseline **license plate detection** `.pt` weights here (ignored by Git).

## Expected Files
- `yolo_plate_best.pt` — Custom fine-tuned Indian plate detector weights (produced in Phase 5).
- `yolo_plate_baseline.pt` — Optional open-licensed baseline plate detector weights (used during Phase 2–4 MVP testing before fine-tuning).

> **Important:** Do NOT rename generic COCO weights (`yolov8n.pt`, `yolov8s.pt`) as plate detector weights. VahanAI detects missing plate weights explicitly and surfaces a `WEIGHTS_MISSING` status rather than producing misleading vehicle bounding boxes.
