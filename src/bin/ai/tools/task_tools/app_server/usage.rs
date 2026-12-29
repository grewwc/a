use aios_kernel::primitives::{LlmReportedTokens, LlmUsageReceipt};

use crate::ai::tools::storage::token_usage_store;

use super::super::backend::UsageSettlement;
use super::events::AppServerUsage;

/// Accumulate one turn's usage from cumulative thread counters.
pub(crate) struct AppServerTurnUsage<'a> {
    settlement: Option<&'a UsageSettlement>,
    default_model: &'a str,
    pub(crate) previous: Option<LlmReportedTokens>,
    pub(crate) reported: LlmReportedTokens,
    model: Option<String>,
    receipt: Option<LlmUsageReceipt>,
}

impl<'a> AppServerTurnUsage<'a> {
    pub(crate) fn new(
        settlement: Option<&'a UsageSettlement>,
        default_model: &'a str,
        previous: Option<LlmReportedTokens>,
    ) -> Self {
        Self {
            settlement,
            default_model,
            previous,
            reported: LlmReportedTokens::default(),
            model: None,
            receipt: None,
        }
    }

    pub(crate) fn observe(
        &mut self,
        usage: AppServerUsage,
        receipt: impl FnOnce() -> LlmUsageReceipt,
    ) {
        let delta = self
            .previous
            .map_or(usage.last, |previous| usage.delta_since(previous));
        self.previous = Some(usage.total);
        if let Some(model) = usage.model {
            self.model = Some(model);
        }
        if self.receipt.is_none() {
            self.reported = delta;
        } else {
            fn add(total: Option<u64>, delta: Option<u64>) -> Option<u64> {
                total?.checked_add(delta?)
            }
            self.reported = LlmReportedTokens {
                prompt_tokens: add(self.reported.prompt_tokens, delta.prompt_tokens),
                completion_tokens: add(self.reported.completion_tokens, delta.completion_tokens),
                cached_prompt_tokens: add(
                    self.reported.cached_prompt_tokens,
                    delta.cached_prompt_tokens,
                ),
                reasoning_tokens: add(self.reported.reasoning_tokens, delta.reasoning_tokens),
            };
        }
        let receipt = self.receipt.get_or_insert_with(receipt);
        if self.settlement.is_some() {
            token_usage_store::record_inflight(
                receipt,
                self.model.as_deref().unwrap_or(self.default_model),
                self.reported,
            );
        }
    }

    pub(crate) fn finish_turn(&mut self, receipt: impl FnOnce() -> LlmUsageReceipt) {
        self.receipt.get_or_insert_with(receipt);
    }
}

impl Drop for AppServerTurnUsage<'_> {
    fn drop(&mut self) {
        if let (Some(settlement), Some(receipt)) = (self.settlement, self.receipt.take()) {
            // Settle any observed usage even on early exit. A successful
            // receipt transaction replaces the in-flight mirror.
            settlement.report(
                Some(self.model.as_deref().unwrap_or(self.default_model)),
                self.reported,
                Some(receipt),
            );
        }
    }
}
