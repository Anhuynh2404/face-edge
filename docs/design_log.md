# FaceEdge V0.1.0-dev — Phase 0
- Target Pi 3B ARM64 Debian 12, USB camera icSpring. User chose Colab, YuNet for detection only, public dataset subject to license, keypad later.
- Custom backbone: 3x3 stem stride 2, four stages of pointwise expansion/depthwise 3x3/projection blocks, conditional skip, ReLU, GAP + 128-D linear. Three width/depth profiles. Common techniques, no pretrained recognition or copied MobileFaceNet layer schedule.
- Early downsampling saves MACs but may lose facial details; GAP loses spatial specificity. Later compare GDC and input 96 as specified.
- Export raw projection; perform identical L2 outside graph to avoid float normalization ops in INT8 graph. Network benchmark includes L2. QDQ INT8 weights/activations for selected ops; some ops/IO remain float in ORT. TFLite integer IO, ncnn backend-native PTQ. Verify actual kernel execution separately if needed.
- Phase 0 uses seeded synthetic RGB noise to avoid face data and licensing. Only graph/speed testing; not representative quantization for accuracy. SPEC mentions face images for calibration; deviation explicitly disclosed; use real permitted representative data in Phase 3. No face dataset or detector weights downloaded.
- Use p95 <= 500 ms as conservative Gate 0 interpretation. FP32 measured for reference, not sufficient to pass INT8 gate. No hardware runtime results yet.
- All runtime tools must be tried; record incompatibilities rather than inventing a result. Benchmark includes model run and L2, excludes camera, detection and alignment. Process RSS not whole module RAM.
- SPEC conflict: tune T_margin on separate calibration split (not final test). Gate 2 comparison on validation/development split; final held-out test only in Phase 5. Proposal, not implemented.
- Security: random networks are not usable for access control. No unlocking code. Later require spoof testing and fail-closed integration; keypad out of scope.
