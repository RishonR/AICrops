# Price normalization specification

CBOT Corn prices are represented in cents per bushel. The minimum outright tick is one quarter cent per bushel, so one normalized tick equals `0.25` cents per bushel. All audit arithmetic uses `decimal.Decimal`; integer ticks are `price_cents / 0.25` and off-grid values fail closed.

Supported representations:

- Decimal cents: `794.25` becomes 3,177 ticks.
- Apostrophe/eighth digit: `794'2`, `794'4`, and `794'6` mean 794 + 2/8, 4/8, and 6/8 cents, or 794.25, 794.50, and 794.75. Only suffixes 0/2/4/6 are accepted for quarter-cent Corn ticks.
- No scaling from dollars is performed on Kinetick rows because their observed values and metadata are already in cents-per-bushel quote scale.

Raw text is preserved beside normalized decimal values and integer ticks. No discrepancy is rounded away. Source authority for contract units/tick remains documented in `independent_reference_sources.csv`; official terminology is blocked until settlement validation passes.
