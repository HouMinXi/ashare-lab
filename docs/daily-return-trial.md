# Daily-return verification trial

Portfolio and benchmark observations are checked separately at daily frequency. A daily return above +30% or below -30% raises `BacktestVerificationRequired` and pauses the affected evaluation. This is a provisional data-quality check, not an investment-loss verdict, stop-loss, sell instruction, cumulative-loss limit, or maximum-drawdown limit.

The boundary is inclusive: exactly +30% and -30% are accepted. An absolute floating-point tolerance of 1e-12 return units prevents roundoff in price ratios from turning equality into an anomaly. Differences of 1e-10 return units beyond either boundary still trigger verification.

The exception names the source, observation date and unmodified value. Original input frames are not clipped, rewritten, or filtered. Non-finite values and invalid prices remain data errors. The current metric retains its existing daily active-return compounding; this trial does not change its estimator or subtract transaction costs.

Walk-forward evaluation propagates the exception rather than skipping a window. The matrix producer writes a `VERIFICATION_REQUIRED` receipt and re-raises instead of writing a completed record. Managed batches use a fresh identifier in each result filename; recovery reads only that dispatch's receipt, never an older generic result. Model and prediction artifact locations stay unchanged. Manual calls without a run identifier retain the legacy filename. A recovered verification receipt pauses the batch before completion is recorded. Supplementary analyses propagate the same hold; when the report already contains a primary verdict, its gate is rewritten as `VERIFICATION_REQUIRED` before the exception leaves the report entry point. A result requiring verification must not receive model-selection credit.

This change does not create an automatic approval registry or a command-line bypass. An operator must reconcile the source observations before rerunning. A verified legitimate extreme is not to be deleted or clipped; enabling that exact verified observation requires an explicit reviewed follow-up, rather than weakening the global trial threshold. No automatic trading or live-data operation is part of this implementation.

The project owner approved this initial two-sided 30% trial on 2026-11-19. The value has not been calibrated for a historical false-rejection rate and is not asserted to be a universal market bound.
