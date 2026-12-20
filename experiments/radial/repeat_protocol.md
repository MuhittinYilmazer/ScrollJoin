2026-12-20T18:47:52+00:00
# Fixed follow-up

Original eight base fits are scored. Pooled quad gate passed but most individual fits did worse than nearest and the second center lost strict quads. Test now, without changing knots, thresholds or solver, on the other strong previously published control: all eight Villa runs with Windcon path loss (the ctrl checkpoints). Evaluate the same pooled gate and individual results. This reuses labels, not generalization. Time post-map preparation and training separately.

On the original eight base fits, also refit with the neural ray rows deleted from the post-map only. This checks whether ray information helps, rather than attributing improvement to it by assumption. Keep original neural supervision in all starting Villa checkpoints. Report the same checks. No tuning.
