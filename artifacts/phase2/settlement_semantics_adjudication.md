# Settlement semantics adjudication

- **Is daily Close documented as settlement-adjusted?** No. Kinetick documents historical EOD availability, and NinjaTrader defines Close as historical bar close prices, but neither direct official source defines the applicable futures daily Close as exchange settlement or settlement-adjusted.
- **Historical futures applicability?** Not established.
- **Repository configuration?** Partial: individual provider-resolved contracts, daily BarsRequest, `DoNotMerge`, and trading-hours assignment exist; the exact runtime template/version and loaded exporter binary are not proven.
- **Different semantics across years?** No empirical difference appears in the 27 available exact comparisons, but no provider methodology or regime-change dates were documented.
- **Do comparisons corroborate settlement behavior?** Yes, for available rows only: 27 exact and 0 nonzero.
- **Can it be the settlement-price target?** No, because the frozen documentation/session criteria fail.
- **Permitted term:** `kinetick_provider_daily_close_candidate`.
- **Prohibited stronger terms:** `kinetick_settlement_adjusted_close` and `official_CME_settlement`.
