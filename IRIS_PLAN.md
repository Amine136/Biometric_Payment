# Iris recognition: safety status and validation plan

## Current decision

Keep `IRIS_RECOGNIZER_BACKEND=demo` for payment flows. The available iris model and ordinary visible-light phone captures have not demonstrated the separation required for safe identity decisions. A confident similarity score alone is not sufficient evidence of an iris match.

## Why it is restricted

The supplied checkpoint was trained on tightly cropped near-infrared iris imagery, while the mobile client uses a visible-light camera. That capture-domain mismatch can cause embeddings to reflect face, lighting, focus, or background characteristics rather than iris texture. Threshold tuning cannot repair overlapping genuine and impostor distributions.

## 1. Validate capture quality

Before evaluating any matcher, make sure the capture pipeline produces a consistently centered, visible iris with adequate radius, focus, illumination, and occlusion checks. Reject poor captures before embedding. Retain the existing localisation and quality-gate behavior, and collect samples at the intended device resolution and distance.

## 2. Measure the matcher

Use a multi-person dataset containing separate genuine captures and true impostor comparisons. Report genuine and impostor similarity distributions, ROC AUC, false-accept rate, false-reject rate, and threshold-specific results. Split by subject and capture session; do not treat repeated frames from a single capture as independent evidence.

## 3. Decide whether to enable it

Enable an iris recognizer only when measured false-accept performance meets the payment-risk requirement, capture-quality failures reject safely, and the model matches the camera spectrum and preprocessing path. Otherwise retain demo mode or remove iris authorization from the flow.

## 4. If the current model cannot validate

Use a visible-light-trained iris pipeline that includes segmentation, polar normalization, and a matching strategy designed for its embedding format. Evaluate it end-to-end on the actual client camera before integrating it into authorization decisions. Licensing, privacy, and biometric-data retention also require review before any deployment.

## Permanent guardrails

- Never claim a biometric modality is secure because it runs successfully.
- Never change a recognition threshold without fresh genuine/impostor measurements.
- Never rely on a single person, a single session, or a single device as a security evaluation.
- Keep payment providers in mock or test mode during development.
