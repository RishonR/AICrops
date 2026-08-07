# AICrops Kinetick Corn Exporter — NinjaTrader 8 installation

## Included source

- `AddOns/AICropsKinetickCornExporter.cs` — supported NinjaScript Add-On source.
- `AICropsKinetickCornExporter.zip` — NinjaScript import archive containing the source at `bin/Custom/AddOns/`.

## Installed source location

The local NinjaTrader custom directory was detected at:

`C:\Users\Agents\Documents\NinjaTrader 8\bin\Custom\AddOns\AICropsKinetickCornExporter.cs`

## Minimum manual actions

1. Close the NinjaScript Editor if it is open, then start or restart NinjaTrader 8.
2. Compile: open **New → NinjaScript Editor**, right-click any script, and select **Compile**. The source is already in the custom Add-Ons folder.
   - Alternative import path: **Tools → Import → NinjaScript Add-On**, select `AICropsKinetickCornExporter.zip`, then compile.
3. Configure the existing Kinetick End Of Day connection under **Connections**. The Add-On identifies an existing configured connection when its normalized displayed/configured name contains both `Kinetick` and `End Of Day` (case-insensitive; hyphens, en/em dashes, and repeated whitespace are normalized), preferring an already-connected match. It deliberately never creates a duplicate connection.
4. Open **Control Center → New → AICrops Kinetick Corn Exporter**. Select **Download All Contracts** after the connection status is Connected, or enable **Run automatically after Kinetick connects**.

## Output and data notes

The Add-On writes only external AICrops files:

- `C:\Users\Agents\AICrops\data\raw\kinetick\corn_contracts\ZC_MM_YYYY_daily.csv`
- `C:\Users\Agents\AICrops\data\processed\kinetick\corn_contract_panel.csv`
- `C:\Users\Agents\AICrops\data\manifests\kinetick_corn_contracts.csv`
- `C:\Users\Agents\AICrops\data\manifests\kinetick_corn_contract_coverage.csv`

It requests the 45 individual `ZC` March/May/July/September/December contracts from 2017–2025 using provider lookup, one-day bars, `DoNotMerge`, and `CME US Futures ETH` trading hours. It writes Kinetick/NinjaTrader daily closes with the explicit metadata label `settlement_adjusted_daily_close_candidate`; this is not an assertion that a value is the official CME settlement. Open interest is intentionally omitted: the documented BarsRequest daily-bar API used here does not expose it.

The exporter uses atomic writes, SHA-256 manifest validation, sequential requests, bounded retries, zero-row records, unavailable-instrument records, duplicate-date validation, and no account/order/trading APIs.
