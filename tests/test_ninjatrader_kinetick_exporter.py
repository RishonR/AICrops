"""Source-level regression tests for the NinjaTrader Kinetick Corn exporter Add-On.

NinjaTrader assemblies are proprietary desktop dependencies and are not imported by the
Python research environment.  These tests protect the published Add-On's declarative
contract and its critical supported-API/safety boundaries.
"""

from __future__ import annotations

from pathlib import Path


ADDON_SOURCE = Path("ninjatrader/AddOns/AICropsKinetickCornExporter.cs")


def _source() -> str:
    return ADDON_SOURCE.read_text(encoding="utf-8")


def test_addon_defines_all_45_standard_corn_contracts() -> None:
    source = _source()
    assert "StartYear = 2017" in source
    assert "EndYear = 2025" in source
    assert "{ 3, 5, 7, 9, 12 }" in source
    assert 'return string.Format(CultureInfo.InvariantCulture, "ZC {0:00}-{1:00}"' in source


def test_addon_uses_supported_provider_bars_request_and_no_merge_apis() -> None:
    source = _source()
    assert "Connection.Connect(" in source
    assert "Connection.ConnectionStatusUpdate" in source
    assert "Instrument.GetInstrument" in source
    assert "new BarsRequest(instrument, request.StartLocal, request.EndLocal)" in source
    assert "BarsPeriodType.Day" in source
    # NinjaTrader 8 exposes this documented setting through the LookupPolicies enum.
    assert "LookupPolicies.Provider" in source
    assert "MergePolicy.DoNotMerge" in source


def test_addon_discovers_an_active_normalized_kinetick_eod_connection() -> None:
    source = _source()
    assert "Connection.Connections.Where(connection => connection != null).ToList()" in source
    assert ".Where(IsKinetickEodConnection)" in source
    assert ".OrderByDescending(connection => connection.Status == ConnectionStatus.Connected)" in source
    assert 'normalizedName.Contains("kinetick") && normalizedName.Contains("end of day")' in source
    assert "character == '-' || character == '\\u2013' || character == '\\u2014'" in source
    assert "char.IsWhiteSpace(replacement)" in source
    assert "char.ToLowerInvariant(replacement)" in source
    assert "Available configured connection names:" in source
    assert 'string.Equals(connection.Options.Name, "Kinetick - End Of Day (Free)"' not in source


def test_addon_declares_atomic_resume_and_validation_safety_guards() -> None:
    source = _source()
    assert "File.Replace" in source
    assert "File.Move(temporaryPath, destinationPath)" in source
    assert "ComputeSha256" in source
    assert "HasValidSuccessfulExport" in source
    assert "Duplicate contract-date rows" in source
    assert "settlement_adjusted_daily_close_candidate" in source
    assert "No trading, brokerage, account, or order APIs are used" in source


def test_addon_exposes_required_control_center_actions() -> None:
    source = _source()
    for label in (
        "Download All Contracts",
        "Retry Failed Contracts",
        "Validate Existing Files",
        "Cancel Current Request",
        "Run automatically after Kinetick connects",
    ):
        assert label in source


def test_addon_uses_persistent_asynchronous_watchdog_protected_bars_requests() -> None:
    source = _source()
    assert "private BarsRequest activeBarsRequest;" in source
    assert "new Timer(OnRequestWatchdogElapsed" in source
    assert "TimeSpan.FromSeconds(90)" in source
    assert "new Action<BarsRequest, ErrorCode, string>" in source
    assert "activeBarsRequest.Request(" in source
    assert "CompleteActiveRequest" in source
    assert "DisposeBarsRequest" in source
    assert "Status = \"timed_out\"" in source
    assert "Thread.Sleep" not in source
    assert ".Wait(" not in source
    assert ".Result" not in source


def test_addon_probes_recent_contract_before_historical_queue() -> None:
    source = _source()
    assert "RecentProbe()" in source
    assert "new ContractRequest(12, 2025, new DateTime(2023, 1, 1)" in source
    assert "TradingHours.All" in source
    assert "Kinetick PriceStatus=" in source


def test_addon_resolves_and_guards_non_null_trading_hours_before_request() -> None:
    source = _source()
    assert "TradingHours.All" in source
    assert 'IndexOf("CBOT Agriculturals ETH", StringComparison.OrdinalIgnoreCase)' in source
    assert 'IndexOf("CBOT", StringComparison.OrdinalIgnoreCase)' in source
    assert 'IndexOf("Agricultur", StringComparison.OrdinalIgnoreCase)' in source
    assert 'string.Equals(template.Name, "Default 24 x 7"' in source
    assert "activeBarsRequest.TradingHours = selectedTradingHours;" in source
    assert "activeBarsRequest == null || activeBarsRequest.Instrument == null || activeBarsRequest.TradingHours == null" in source
    assert '"trading_hours_unavailable"' in source
    assert "FailForUnavailableTradingHours" in source
    assert source.index("ResolveTradingHours()") < source.index("new BarsRequest(instrument, request.StartLocal, request.EndLocal)")


def test_addon_exposes_and_logs_repaired_build_version() -> None:
    source = _source()
    assert 'internal const string Version = "2026-08-06-v3";' in source
    assert 'Text = "Build: " + ExporterBuild.Version' in source
    assert '"Build={0}; requesting {1}' in source
