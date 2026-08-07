// AICrops Kinetick Corn exporter for NinjaTrader 8.
// Supported APIs only: Connection, Instrument.GetInstrument, and BarsRequest.
// No trading, brokerage, account, or order APIs are used.
#region Using declarations
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.Gui;
using NinjaTrader.Gui.Tools;
using NinjaTrader.NinjaScript;
#endregion

namespace NinjaTrader.NinjaScript.AddOns
{
    internal static class ExporterBuild
    {
        internal const string Version = "2026-08-06-v3";
    }

    public sealed class AICropsKinetickCornExporter : AddOnBase
    {
        private readonly ExportCoordinator coordinator = new ExportCoordinator();
        private NTMenuItem menuItem;
        private AICropsKinetickCornExporterWindow exporterWindow;

        protected override void OnStateChange()
        {
            if (State == State.Active)
            {
                Connection.ConnectionStatusUpdate += OnConnectionStatusUpdate;
                coordinator.StatusChanged += UpdateWindow;
                coordinator.EnsureKinetickConnection();
            }
            else if (State == State.Terminated)
            {
                Connection.ConnectionStatusUpdate -= OnConnectionStatusUpdate;
                coordinator.StatusChanged -= UpdateWindow;
                coordinator.Dispose();
            }
        }

        protected override void OnWindowCreated(Window window)
        {
            ControlCenter controlCenter = window as ControlCenter;
            if (controlCenter == null)
                return;

            menuItem = new NTMenuItem { Header = "AICrops Kinetick Corn Exporter" };
            menuItem.Click += OnMenuItemClick;
            controlCenter.MainMenu.Add(menuItem);
        }

        protected override void OnWindowDestroyed(Window window)
        {
            ControlCenter controlCenter = window as ControlCenter;
            if (controlCenter != null && menuItem != null)
            {
                menuItem.Click -= OnMenuItemClick;
                controlCenter.MainMenu.Remove(menuItem);
                menuItem = null;
            }
        }

        private void OnMenuItemClick(object sender, RoutedEventArgs eventArgs)
        {
            if (exporterWindow == null || !exporterWindow.IsLoaded)
            {
                exporterWindow = new AICropsKinetickCornExporterWindow(coordinator);
                exporterWindow.Closed += delegate { exporterWindow = null; };
                exporterWindow.Show();
            }
            else
                exporterWindow.Activate();
        }

        private void OnConnectionStatusUpdate(object sender, ConnectionStatusEventArgs eventArgs)
        {
            coordinator.HandleConnectionStatus(eventArgs);
        }

        private void UpdateWindow(ExporterStatus status)
        {
            if (exporterWindow != null)
                exporterWindow.Dispatcher.InvokeAsync(new Action(delegate { exporterWindow.UpdateStatus(status); }));
        }
    }

    internal sealed class AICropsKinetickCornExporterWindow : NTWindow
    {
        private readonly ExportCoordinator coordinator;
        private readonly TextBlock currentContract = new TextBlock();
        private readonly TextBlock counts = new TextBlock();
        private readonly TextBlock outputDirectory = new TextBlock();
        private readonly TextBlock statusLog = new TextBlock { TextWrapping = TextWrapping.Wrap };
        private readonly ProgressBar progress = new ProgressBar { Minimum = 0, Maximum = ContractCatalog.TotalContracts, Height = 18 };
        private readonly CheckBox runAfterConnect = new CheckBox { Content = "Run automatically after Kinetick connects" };

        internal AICropsKinetickCornExporterWindow(ExportCoordinator coordinator)
        {
            this.coordinator = coordinator;
            Caption = "AICrops Kinetick Corn Exporter";
            Width = 720;
            Height = 390;
            MinWidth = 600;
            MinHeight = 320;

            StackPanel panel = new StackPanel { Margin = new Thickness(12) };
            WrapPanel actions = new WrapPanel { Margin = new Thickness(0, 0, 0, 10) };
            actions.Children.Add(Button("Download All Contracts", delegate { coordinator.StartAll(); }));
            actions.Children.Add(Button("Retry Failed Contracts", delegate { coordinator.RetryFailed(); }));
            actions.Children.Add(Button("Validate Existing Files", delegate { coordinator.ValidateExistingFiles(); }));
            actions.Children.Add(Button("Cancel Current Request", delegate { coordinator.CancelCurrentRequest(); }));
            panel.Children.Add(actions);
            panel.Children.Add(new TextBlock
            {
                Text = "Build: " + ExporterBuild.Version,
                FontWeight = FontWeights.Bold,
                Margin = new Thickness(0, 0, 0, 6)
            });
            runAfterConnect.IsChecked = coordinator.RunAutomaticallyAfterKinetickConnect;
            runAfterConnect.Checked += delegate { coordinator.RunAutomaticallyAfterKinetickConnect = true; };
            runAfterConnect.Unchecked += delegate { coordinator.RunAutomaticallyAfterKinetickConnect = false; };
            panel.Children.Add(runAfterConnect);
            panel.Children.Add(progress);
            panel.Children.Add(currentContract);
            panel.Children.Add(counts);
            panel.Children.Add(outputDirectory);
            panel.Children.Add(new TextBlock { Text = "Status log:", Margin = new Thickness(0, 10, 0, 0) });
            panel.Children.Add(statusLog);
            Content = panel;
            UpdateStatus(coordinator.Snapshot());
        }

        private static Button Button(string label, Action action)
        {
            Button button = new Button { Content = label, Margin = new Thickness(0, 0, 8, 0), Padding = new Thickness(8, 4, 8, 4) };
            button.Click += delegate { action(); };
            return button;
        }

        internal void UpdateStatus(ExporterStatus status)
        {
            progress.Value = status.Completed + status.Failed;
            currentContract.Text = "Current contract: " + status.CurrentContract;
            counts.Text = string.Format(CultureInfo.InvariantCulture, "Completed: {0}/{1}; failed: {2}", status.Completed, ContractCatalog.TotalContracts, status.Failed);
            outputDirectory.Text = "Output directory: " + ExportPaths.RawDirectory;
            statusLog.Text = status.Log;
        }
    }

    internal static class ContractCatalog
    {
        internal const int StartYear = 2017;
        internal const int EndYear = 2025;
        internal const int TotalContracts = 45;
        private static readonly int[] Months = { 3, 5, 7, 9, 12 };

        internal static IEnumerable<ContractRequest> All()
        {
            for (int year = StartYear; year <= EndYear; year++)
                foreach (int month in Months)
                    yield return new ContractRequest(month, year);
        }

        internal static ContractRequest RecentProbe()
        {
            return new ContractRequest(12, 2025, new DateTime(2023, 1, 1), new DateTime(2025, 12, 31, 23, 59, 59));
        }

        internal static string NinjaTraderName(int month, int year)
        {
            return string.Format(CultureInfo.InvariantCulture, "ZC {0:00}-{1:00}", month, year % 100);
        }
    }

    internal sealed class ContractRequest
    {
        internal ContractRequest(int month, int year)
            : this(month, year, new DateTime(year - 2, 1, 1), new DateTime(year, 12, 31, 23, 59, 59))
        {
        }

        internal ContractRequest(int month, int year, DateTime startLocal, DateTime endLocal)
        {
            ContractMonth = month;
            ContractYear = year;
            Instrument = ContractCatalog.NinjaTraderName(month, year);
            StartLocal = startLocal;
            EndLocal = endLocal;
        }

        internal int ContractMonth { get; private set; }
        internal int ContractYear { get; private set; }
        internal string Instrument { get; private set; }
        internal DateTime StartLocal { get; private set; }
        internal DateTime EndLocal { get; private set; }
        internal string FileName { get { return string.Format(CultureInfo.InvariantCulture, "ZC_{0:00}_{1}_daily.csv", ContractMonth, ContractYear); } }
    }

    internal static class ExportPaths
    {
        internal static readonly string Root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "AICrops");
        internal static readonly string RawDirectory = Path.Combine(Root, "data", "raw", "kinetick", "corn_contracts");
        internal static readonly string ProcessedPanelPath = Path.Combine(Root, "data", "processed", "kinetick", "corn_contract_panel.csv");
        internal static readonly string ManifestPath = Path.Combine(Root, "data", "manifests", "kinetick_corn_contracts.csv");
    }

    internal sealed class ExportCoordinator : IDisposable
    {
        private const int MaxAttempts = 3;
        private readonly Queue<ContractRequest> queue = new Queue<ContractRequest>();
        private readonly Dictionary<string, ManifestRecord> manifest = new Dictionary<string, ManifestRecord>(StringComparer.OrdinalIgnoreCase);
        private readonly List<string> logLines = new List<string>();
        private readonly object requestGate = new object();
        private Connection kinetick;
        private ContractRequest activeRequest;
        private BarsRequest activeBarsRequest;
        private Timer activeRequestWatchdog;
        private Instrument activeInstrument;
        private int activeAttempt;
        private bool waitingForRecentProbe;
        private bool requestInFlight;
        private bool disposed;
        private int completed;
        private int failed;

        internal event Action<ExporterStatus> StatusChanged;
        internal bool RunAutomaticallyAfterKinetickConnect { get; set; }

        internal ExportCoordinator()
        {
            ManifestStore.Load(ExportPaths.ManifestPath, manifest);
        }

        internal ExporterStatus Snapshot()
        {
            int firstLogLine = Math.Max(0, logLines.Count - 8);
            return new ExporterStatus(activeRequest == null ? "None" : activeRequest.Instrument, completed, failed, string.Join(Environment.NewLine, logLines.Skip(firstLogLine).ToArray()));
        }

        internal void EnsureKinetickConnection()
        {
            if (disposed)
                return;

            List<Connection> connections = Connection.Connections.Where(connection => connection != null).ToList();
            LogAvailableConnectionNames(connections);
            kinetick = FindPreferredKinetickEodConnection(connections);
            if (kinetick == null)
            {
                AddLog("Configured Kinetick End Of Day connection not found. The exporter accepts normalized configured/display names containing both 'Kinetick' and 'End Of Day' and will not create another connection.");
                return;
            }
            if (kinetick.Status != ConnectionStatus.Connected)
            {
                AddLog("Connecting configured Kinetick EOD feed: " + ConfiguredConnectionName(kinetick) + ".");
                Connection.Connect(kinetick.Options);
            }
            else
                AddLog("Kinetick EOD feed already connected: " + ConfiguredConnectionName(kinetick) + ".");
        }

        internal void HandleConnectionStatus(ConnectionStatusEventArgs eventArgs)
        {
            if (eventArgs.Connection == null || !IsKinetickEodConnection(eventArgs.Connection))
                return;

            if (eventArgs.Status != ConnectionStatus.Connected)
            {
                Connection connectedKinetick = FindPreferredKinetickEodConnection(Connection.Connections.Where(connection => connection != null));
                if (connectedKinetick != null && connectedKinetick.Status == ConnectionStatus.Connected && !ReferenceEquals(connectedKinetick, eventArgs.Connection))
                {
                    kinetick = connectedKinetick;
                    AddLog("Keeping already-connected Kinetick EOD feed: " + ConfiguredConnectionName(kinetick) + ".");
                    return;
                }
            }
            kinetick = eventArgs.Connection;
            if (eventArgs.Status == ConnectionStatus.Connected)
            {
                AddLog("Kinetick EOD feed connected.");
                if (RunAutomaticallyAfterKinetickConnect)
                    StartAll();
                else
                    Pump();
            }
            else if (eventArgs.Status == ConnectionStatus.ConnectionLost || eventArgs.Status == ConnectionStatus.Disconnected)
            {
                AddLog("Kinetick connection is unavailable; completing any in-flight request without writing a result.");
                FailActiveRequestForConnectionLoss();
            }
        }

        private static bool IsKinetickEodConnection(Connection connection)
        {
            string normalizedName = NormalizeConnectionName(ConfiguredConnectionName(connection));
            return normalizedName.Contains("kinetick") && normalizedName.Contains("end of day");
        }

        private static Connection FindPreferredKinetickEodConnection(IEnumerable<Connection> connections)
        {
            return connections
                .Where(IsKinetickEodConnection)
                .OrderByDescending(connection => connection.Status == ConnectionStatus.Connected)
                .FirstOrDefault();
        }

        private static string ConfiguredConnectionName(Connection connection)
        {
            if (connection == null || connection.Options == null || string.IsNullOrWhiteSpace(connection.Options.Name))
                return "<unnamed connection>";
            return connection.Options.Name;
        }

        private static string NormalizeConnectionName(string name)
        {
            if (string.IsNullOrWhiteSpace(name))
                return string.Empty;

            StringBuilder normalized = new StringBuilder(name.Length);
            bool previousWasWhitespace = false;
            foreach (char character in name)
            {
                char replacement = character == '-' || character == '\u2013' || character == '\u2014' ? ' ' : character;
                if (char.IsWhiteSpace(replacement))
                {
                    if (!previousWasWhitespace)
                        normalized.Append(' ');
                    previousWasWhitespace = true;
                }
                else
                {
                    normalized.Append(char.ToLowerInvariant(replacement));
                    previousWasWhitespace = false;
                }
            }
            return normalized.ToString().Trim();
        }

        private void LogAvailableConnectionNames(IEnumerable<Connection> connections)
        {
            string names = string.Join(", ", connections.Select(ConfiguredConnectionName).ToArray());
            AddLog("Available configured connection names: " + (string.IsNullOrWhiteSpace(names) ? "<none>" : names));
        }

        internal void StartAll()
        {
            if (requestInFlight)
            {
                AddLog("A request is already in flight; use Cancel Current Request before starting another run.");
                return;
            }
            if (!IsConnected())
            {
                AddLog("Waiting for Kinetick EOD connection before export.");
                EnsureKinetickConnection();
                return;
            }
            ResetRun();
            waitingForRecentProbe = true;
            queue.Enqueue(ContractCatalog.RecentProbe());
            AddLog("Running recent-contract provider probe ZC 12-25 before the historical queue.");
            Pump();
        }

        internal void RetryFailed()
        {
            if (!IsConnected())
            {
                AddLog("Waiting for Kinetick EOD connection before retry.");
                EnsureKinetickConnection();
                return;
            }
            ResetRun();
            foreach (ManifestRecord record in manifest.Values.Where(value => value.Status != "success"))
                queue.Enqueue(new ContractRequest(record.ContractMonth, record.ContractYear));
            Pump();
        }

        internal void ValidateExistingFiles()
        {
            int valid = 0;
            int invalid = 0;
            foreach (ContractRequest request in ContractCatalog.All())
            {
                ManifestRecord record;
                string path = Path.Combine(ExportPaths.RawDirectory, request.FileName);
                if (manifest.TryGetValue(request.Instrument, out record) && ManifestStore.HasValidSuccessfulExport(record, path))
                    valid++;
                else
                    invalid++;
            }
            BuildPanelAndCoverageReport();
            AddLog(string.Format(CultureInfo.InvariantCulture, "Existing-file validation: {0} valid, {1} missing/invalid.", valid, invalid));
        }

        private void ResetRun()
        {
            queue.Clear();
            completed = 0;
            failed = 0;
            activeRequest = null;
            waitingForRecentProbe = false;
        }

        private bool IsConnected()
        {
            return kinetick != null && kinetick.Status == ConnectionStatus.Connected;
        }

        private void Pump()
        {
            if (disposed || requestInFlight)
                return;
            if (!IsConnected())
            {
                AddLog("Paused: Kinetick EOD is not connected.");
                return;
            }
            if (queue.Count == 0)
            {
                activeRequest = null;
                BuildPanelAndCoverageReport();
                AddLog("Export queue complete.");
                return;
            }
            activeRequest = queue.Dequeue();
            Instrument instrument = Instrument.GetInstrument(activeRequest.Instrument, false);
            if (instrument == null)
            {
                FinalizeFailure(activeRequest, "InstrumentNotFound", "NinjaTrader could not resolve the configured individual contract.");
                Pump();
                return;
            }
            RequestBars(activeRequest, instrument, 1);
        }

        private void RequestBars(ContractRequest request, Instrument instrument, int attempt)
        {
            if (!IsConnected())
            {
                FinalizeFailure(request, "ConnectionLost", "Kinetick EOD disconnected before request execution.");
                Pump();
                return;
            }
            TradingHours selectedTradingHours = ResolveTradingHours();
            if (selectedTradingHours == null)
            {
                FailForUnavailableTradingHours(request);
                return;
            }

            BarsRequest barsRequest = new BarsRequest(instrument, request.StartLocal, request.EndLocal);
            barsRequest.BarsPeriod = new BarsPeriod { BarsPeriodType = BarsPeriodType.Day, Value = 1 };
            barsRequest.LookupPolicy = LookupPolicies.Provider;
            barsRequest.MergePolicy = MergePolicy.DoNotMerge;
            lock (requestGate)
            {
                activeBarsRequest = barsRequest;
                activeInstrument = instrument;
                activeAttempt = attempt;
                activeBarsRequest.TradingHours = selectedTradingHours;
                requestInFlight = true;
                activeRequestWatchdog = new Timer(OnRequestWatchdogElapsed, barsRequest, TimeSpan.FromSeconds(90), Timeout.InfiniteTimeSpan);
            }
            AddLog(RequestDiagnostics(request, instrument, barsRequest, attempt));
            try
            {
                if (activeBarsRequest == null || activeBarsRequest.Instrument == null || activeBarsRequest.TradingHours == null)
                {
                    if (CompleteActiveRequest(barsRequest))
                    {
                        DisposeBarsRequest(barsRequest);
                        FailForUnavailableTradingHours(request);
                    }
                    return;
                }
                activeBarsRequest.Request(new Action<BarsRequest, ErrorCode, string>((bars, errorCode, errorMessage) => HandleBarsResponse(bars, request, instrument, attempt, errorCode, errorMessage)));
            }
            catch (Exception exception)
            {
                if (CompleteActiveRequest(barsRequest))
                {
                    DisposeBarsRequest(barsRequest);
                    RetryOrRecordFailure(request, instrument, attempt, "RequestException", exception.Message, false);
                }
            }
        }

        private void FinalizeFailure(ContractRequest request, string code, string message)
        {
            manifest[request.Instrument] = ManifestRecord.Failure(request, code, message);
            ManifestStore.Save(ExportPaths.ManifestPath, manifest.Values);
            failed++;
            AddLog("Failed " + request.Instrument + ": " + code + " — " + message);
        }

        private void FailForUnavailableTradingHours(ContractRequest request)
        {
            FinalizeFailure(request, "trading_hours_unavailable", "No usable TradingHours template was available for this instrument.");
            if (waitingForRecentProbe && request.Instrument == ContractCatalog.RecentProbe().Instrument)
            {
                queue.Clear();
                AddLog("Recent probe could not resolve TradingHours; historical queue was not started.");
                return;
            }
            Pump();
        }

        private static TradingHours ResolveTradingHours()
        {
            List<TradingHours> templates = TradingHours.All
                .Where(template => template != null && !string.IsNullOrWhiteSpace(template.Name))
                .ToList();
            TradingHours selected = templates.FirstOrDefault(template =>
                template.Name.IndexOf("CBOT Agriculturals ETH", StringComparison.OrdinalIgnoreCase) >= 0);
            if (selected == null)
                selected = templates.FirstOrDefault(template =>
                    template.Name.IndexOf("CBOT", StringComparison.OrdinalIgnoreCase) >= 0
                    && template.Name.IndexOf("Agricultur", StringComparison.OrdinalIgnoreCase) >= 0);
            if (selected == null)
                selected = templates.FirstOrDefault(template =>
                    string.Equals(template.Name, "Default 24 x 7", StringComparison.OrdinalIgnoreCase));
            return selected;
        }

        internal void CancelCurrentRequest()
        {
            BarsRequest request = activeBarsRequest;
            ContractRequest contract = activeRequest;
            Instrument instrument = activeInstrument;
            int attempt = activeAttempt;
            if (request == null || contract == null || !CompleteActiveRequest(request)) { AddLog("There is no active BarsRequest to cancel."); return; }
            DisposeBarsRequest(request);
            AddLog("Cancelled active request for " + contract.Instrument + ".");
            RetryOrRecordFailure(contract, instrument, attempt, "Cancelled", "Cancelled by user.", false);
        }

        private void HandleBarsResponse(BarsRequest response, ContractRequest request, Instrument instrument, int attempt, ErrorCode errorCode, string errorMessage)
        {
            if (!CompleteActiveRequest(response)) return;
            try
            {
                if (!IsConnected()) RetryOrRecordFailure(request, instrument, attempt, "ConnectionLost", "Kinetick EOD disconnected while the request was in flight.", false);
                else if (errorCode != ErrorCode.NoError) RetryOrRecordFailure(request, instrument, attempt, errorCode.ToString(), errorMessage ?? "Provider request failed.", true);
                else
                {
                    List<DailyBar> rows = DailyBar.FromBars(response.Bars, request);
                    ContractCsvStore.WriteContract(request, rows);
                    manifest[request.Instrument] = ManifestRecord.Success(request, rows, Path.Combine(ExportPaths.RawDirectory, request.FileName));
                    ManifestStore.Save(ExportPaths.ManifestPath, manifest.Values);
                    completed++;
                    AddLog(string.Format(CultureInfo.InvariantCulture, "Exported {0}: {1} rows.", request.Instrument, rows.Count));
                    ReleaseHistoricalQueueAfterProbe(true);
                    Pump();
                }
            }
            catch (Exception exception) { RetryOrRecordFailure(request, instrument, attempt, "ExportValidationError", exception.Message, false); }
            finally { DisposeBarsRequest(response); }
        }

        private void OnRequestWatchdogElapsed(object state)
        {
            BarsRequest request = state as BarsRequest;
            if (request == null || !CompleteActiveRequest(request)) return;
            ContractRequest contract = activeRequest; Instrument instrument = activeInstrument; int attempt = activeAttempt;
            DisposeBarsRequest(request);
            AddLog(string.Format(CultureInfo.InvariantCulture, "Timed out after 90 seconds: {0}; requested {1:u} through {2:u}.", contract.Instrument, contract.StartLocal, contract.EndLocal));
            RetryOrRecordFailure(contract, instrument, attempt, "TimedOut", "No BarsRequest callback within 90 seconds.", false);
        }

        private void FailActiveRequestForConnectionLoss()
        {
            BarsRequest request = activeBarsRequest;
            if (request == null || !CompleteActiveRequest(request)) return;
            ContractRequest contract = activeRequest; Instrument instrument = activeInstrument; int attempt = activeAttempt;
            DisposeBarsRequest(request);
            RetryOrRecordFailure(contract, instrument, attempt, "ConnectionLost", "Kinetick EOD connection was lost.", false);
        }

        private bool CompleteActiveRequest(BarsRequest request)
        {
            lock (requestGate)
            {
                if (!requestInFlight || !ReferenceEquals(activeBarsRequest, request)) return false;
                requestInFlight = false;
                if (activeRequestWatchdog != null) { activeRequestWatchdog.Dispose(); activeRequestWatchdog = null; }
                activeBarsRequest = null;
                return true;
            }
        }

        private static void DisposeBarsRequest(BarsRequest request) { if (request != null) request.Dispose(); }

        private void RetryOrRecordFailure(ContractRequest request, Instrument instrument, int attempt, string code, string message, bool cleanProviderError)
        {
            if (attempt < MaxAttempts) { AddLog("Retrying " + request.Instrument + " after " + code + "."); RequestBars(request, instrument, attempt + 1); return; }
            if (code == "TimedOut") FinalizeTimedOut(request, message); else FinalizeFailure(request, code, message);
            if (waitingForRecentProbe && request.Instrument == ContractCatalog.RecentProbe().Instrument && !cleanProviderError) { queue.Clear(); AddLog("Recent probe did not complete cleanly; historical queue was not started."); return; }
            ReleaseHistoricalQueueAfterProbe(cleanProviderError);
            Pump();
        }

        private void FinalizeTimedOut(ContractRequest request, string message)
        {
            manifest[request.Instrument] = ManifestRecord.TimedOut(request, message);
            ManifestStore.Save(ExportPaths.ManifestPath, manifest.Values);
            failed++;
            AddLog("Timed out " + request.Instrument + ": " + message);
        }

        private void ReleaseHistoricalQueueAfterProbe(bool probeCompletedCleanly)
        {
            if (!waitingForRecentProbe || !probeCompletedCleanly) return;
            waitingForRecentProbe = false;
            foreach (ContractRequest request in ContractCatalog.All().Where(value => value.Instrument != ContractCatalog.RecentProbe().Instrument))
            {
                ManifestRecord previous; string path = Path.Combine(ExportPaths.RawDirectory, request.FileName);
                if (manifest.TryGetValue(request.Instrument, out previous) && ManifestStore.HasValidSuccessfulExport(previous, path)) { completed++; AddLog("Skipped verified export: " + request.Instrument); }
                else queue.Enqueue(request);
            }
            AddLog("Recent contract probe completed cleanly; historical queue released.");
        }

        private string RequestDiagnostics(ContractRequest request, Instrument instrument, BarsRequest barsRequest, int attempt)
        {
            string masterName = instrument.MasterInstrument == null ? "<none>" : instrument.MasterInstrument.Name;
            string tradingHours = barsRequest.TradingHours == null ? "<unresolved>" : barsRequest.TradingHours.Name;
            string priceStatus = kinetick == null ? "<no connection>" : kinetick.PriceStatus.ToString();
            return string.Format(CultureInfo.InvariantCulture, "Build={0}; requesting {1}, attempt {2}/{3}; FullName={4}; Master={5}; start={6:u}; end={7:u}; BarsPeriod={8}/{9}; LookupPolicy={10}; MergePolicy={11}; TradingHours={12}; Kinetick PriceStatus={13}.", ExporterBuild.Version, request.Instrument, attempt, MaxAttempts, instrument.FullName, masterName, request.StartLocal, request.EndLocal, barsRequest.BarsPeriod.BarsPeriodType, barsRequest.BarsPeriod.Value, barsRequest.LookupPolicy, barsRequest.MergePolicy, tradingHours, priceStatus);
        }

        private void BuildPanelAndCoverageReport()
        {
            List<DailyBar> allRows = new List<DailyBar>();
            foreach (ContractRequest request in ContractCatalog.All())
            {
                string path = Path.Combine(ExportPaths.RawDirectory, request.FileName);
                if (File.Exists(path))
                    allRows.AddRange(ContractCsvStore.ReadContract(path));
            }
            ContractCsvStore.WritePanel(allRows);
            CoverageReportStore.Write(manifest.Values);
        }

        private void AddLog(string message)
        {
            logLines.Add(DateTime.UtcNow.ToString("u", CultureInfo.InvariantCulture) + " " + message);
            if (logLines.Count > 100)
                logLines.RemoveAt(0);
            Action<ExporterStatus> handler = StatusChanged;
            if (handler != null)
                handler(Snapshot());
        }

        public void Dispose()
        {
            disposed = true;
            BarsRequest request = activeBarsRequest;
            if (request != null && CompleteActiveRequest(request))
                DisposeBarsRequest(request);
        }
    }

    internal sealed class DailyBar
    {
        internal DateTime Date;
        internal string Instrument;
        internal int ContractMonth;
        internal int ContractYear;
        internal double Open;
        internal double High;
        internal double Low;
        internal double Close;
        internal long Volume;
        internal DateTime RequestStart;
        internal DateTime RequestEnd;

        internal static List<DailyBar> FromBars(Bars bars, ContractRequest request)
        {
            List<DailyBar> rows = new List<DailyBar>();
            if (bars == null)
                return rows;
            HashSet<DateTime> dates = new HashSet<DateTime>();
            for (int index = 0; index < bars.Count; index++)
            {
                DailyBar row = new DailyBar
                {
                    Date = bars.GetTime(index).Date,
                    Instrument = request.Instrument,
                    ContractMonth = request.ContractMonth,
                    ContractYear = request.ContractYear,
                    Open = bars.GetOpen(index),
                    High = bars.GetHigh(index),
                    Low = bars.GetLow(index),
                    Close = bars.GetClose(index),
                    Volume = bars.GetVolume(index),
                    RequestStart = request.StartLocal,
                    RequestEnd = request.EndLocal
                };
                Validate(row);
                if (!dates.Add(row.Date))
                    throw new InvalidDataException("Duplicate contract-date rows returned by NinjaTrader.");
                rows.Add(row);
            }
            return rows.OrderBy(row => row.Date).ToList();
        }

        internal static void Validate(DailyBar row)
        {
            if (row.Date == DateTime.MinValue || !Finite(row.Open) || !Finite(row.High) || !Finite(row.Low) || !Finite(row.Close))
                throw new InvalidDataException("Returned bar has an invalid date or non-numeric OHLC value.");
            if (row.High < row.Low)
                throw new InvalidDataException("Returned bar has high below low.");
            if (row.Close < row.Low || row.Close > row.High)
                throw new InvalidDataException("Returned close is outside the daily high/low range.");
            if (row.Volume < 0)
                throw new InvalidDataException("Returned bar has negative volume.");
        }

        private static bool Finite(double value)
        {
            return !double.IsNaN(value) && !double.IsInfinity(value);
        }
    }

    internal static class ContractCsvStore
    {
        private const string Header = "instrument,contract_month,contract_year,date,open,high,low,close,volume,provider,merge_policy,requested_start_date,requested_end_date,export_timestamp_utc,close_metadata";

        internal static void WriteContract(ContractRequest request, IList<DailyBar> rows)
        {
            string destination = Path.Combine(ExportPaths.RawDirectory, request.FileName);
            if (File.Exists(destination))
                throw new IOException("Refusing to overwrite an existing contract file; validate it or remove only an invalid file first.");
            List<string> lines = new List<string> { Header };
            string exportedAt = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture);
            foreach (DailyBar row in rows.OrderBy(value => value.Date))
                lines.Add(string.Join(",", new[] { row.Instrument, row.ContractMonth.ToString(CultureInfo.InvariantCulture), row.ContractYear.ToString(CultureInfo.InvariantCulture), row.Date.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), Number(row.Open), Number(row.High), Number(row.Low), Number(row.Close), row.Volume.ToString(CultureInfo.InvariantCulture), "Kinetick - End Of Day (Free)", "DoNotMerge", row.RequestStart.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), row.RequestEnd.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), exportedAt, "settlement_adjusted_daily_close_candidate" }.Select(Escape)));
            AtomicWrite(destination, lines);
        }

        internal static List<DailyBar> ReadContract(string path)
        {
            List<DailyBar> rows = new List<DailyBar>();
            string[] lines = File.ReadAllLines(path, Encoding.UTF8);
            foreach (string line in lines.Skip(1))
            {
                string[] fields = CsvFields(line);
                if (fields.Length != 15)
                    throw new InvalidDataException("Contract CSV has an invalid schema: " + path);
                DailyBar row = new DailyBar
                {
                    Instrument = fields[0], ContractMonth = int.Parse(fields[1], CultureInfo.InvariantCulture), ContractYear = int.Parse(fields[2], CultureInfo.InvariantCulture), Date = DateTime.ParseExact(fields[3], "yyyy-MM-dd", CultureInfo.InvariantCulture), Open = double.Parse(fields[4], CultureInfo.InvariantCulture), High = double.Parse(fields[5], CultureInfo.InvariantCulture), Low = double.Parse(fields[6], CultureInfo.InvariantCulture), Close = double.Parse(fields[7], CultureInfo.InvariantCulture), Volume = long.Parse(fields[8], CultureInfo.InvariantCulture), RequestStart = DateTime.ParseExact(fields[11], "yyyy-MM-dd", CultureInfo.InvariantCulture), RequestEnd = DateTime.ParseExact(fields[12], "yyyy-MM-dd", CultureInfo.InvariantCulture)
                };
                DailyBar.Validate(row);
                rows.Add(row);
            }
            if (rows.GroupBy(row => new { row.Instrument, row.Date }).Any(group => group.Count() != 1))
                throw new InvalidDataException("Duplicate contract-date rows found in contract CSV.");
            return rows;
        }

        internal static void WritePanel(IList<DailyBar> rows)
        {
            List<DailyBar> ordered = rows.OrderBy(row => row.Instrument).ThenBy(row => row.Date).ToList();
            if (ordered.GroupBy(row => new { row.Instrument, row.Date }).Any(group => group.Count() != 1))
                throw new InvalidDataException("Duplicate contract-date rows prevent normalized panel creation.");
            List<string> lines = new List<string> { Header };
            foreach (DailyBar row in ordered)
                lines.Add(string.Join(",", new[] { row.Instrument, row.ContractMonth.ToString(CultureInfo.InvariantCulture), row.ContractYear.ToString(CultureInfo.InvariantCulture), row.Date.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), Number(row.Open), Number(row.High), Number(row.Low), Number(row.Close), row.Volume.ToString(CultureInfo.InvariantCulture), "Kinetick - End Of Day (Free)", "DoNotMerge", row.RequestStart.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), row.RequestEnd.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture), "settlement_adjusted_daily_close_candidate" }.Select(Escape)));
            AtomicWrite(ExportPaths.ProcessedPanelPath, lines);
        }

        private static string Number(double value) { return value.ToString("R", CultureInfo.InvariantCulture); }
        private static string Escape(string value) { return "\"" + value.Replace("\"", "\"\"") + "\""; }
        internal static string[] CsvFields(string line)
        {
            List<string> fields = new List<string>();
            StringBuilder value = new StringBuilder();
            bool quoted = false;
            for (int index = 0; index < line.Length; index++)
            {
                char current = line[index];
                if (current == '"')
                {
                    if (quoted && index + 1 < line.Length && line[index + 1] == '"') { value.Append(current); index++; }
                    else quoted = !quoted;
                }
                else if (current == ',' && !quoted) { fields.Add(value.ToString()); value.Clear(); }
                else value.Append(current);
            }
            fields.Add(value.ToString());
            return fields.ToArray();
        }
        internal static void AtomicWrite(string destinationPath, IEnumerable<string> lines)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(destinationPath));
            string temporaryPath = destinationPath + ".partial." + Guid.NewGuid().ToString("N", CultureInfo.InvariantCulture);
            File.WriteAllLines(temporaryPath, lines, new UTF8Encoding(false));
            if (File.Exists(destinationPath))
                File.Replace(temporaryPath, destinationPath, null);
            else
                File.Move(temporaryPath, destinationPath);
        }
    }

    internal sealed class ManifestRecord
    {
        internal string Instrument;
        internal int ContractMonth;
        internal int ContractYear;
        internal DateTime RequestStart;
        internal DateTime RequestEnd;
        internal string EarliestDate;
        internal string LatestDate;
        internal int RowCount;
        internal string LocalPath;
        internal long FileSize;
        internal string Sha256;
        internal string ExportTimestamp;
        internal string Status;
        internal string ErrorCode;
        internal string ErrorMessage;

        internal static ManifestRecord Success(ContractRequest request, IList<DailyBar> rows, string path)
        {
            FileInfo info = new FileInfo(path);
            return new ManifestRecord { Instrument = request.Instrument, ContractMonth = request.ContractMonth, ContractYear = request.ContractYear, RequestStart = request.StartLocal, RequestEnd = request.EndLocal, EarliestDate = rows.Count == 0 ? "" : rows.Min(row => row.Date).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), LatestDate = rows.Count == 0 ? "" : rows.Max(row => row.Date).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), RowCount = rows.Count, LocalPath = path, FileSize = info.Length, Sha256 = ManifestStore.ComputeSha256(path), ExportTimestamp = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture), Status = "success", ErrorCode = "", ErrorMessage = "" };
        }

        internal static ManifestRecord Failure(ContractRequest request, string code, string message)
        {
            return new ManifestRecord { Instrument = request.Instrument, ContractMonth = request.ContractMonth, ContractYear = request.ContractYear, RequestStart = request.StartLocal, RequestEnd = request.EndLocal, EarliestDate = "", LatestDate = "", RowCount = 0, LocalPath = Path.Combine(ExportPaths.RawDirectory, request.FileName), FileSize = 0, Sha256 = "", ExportTimestamp = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture), Status = "failed", ErrorCode = code, ErrorMessage = message ?? "" };
        }

        internal static ManifestRecord TimedOut(ContractRequest request, string message)
        {
            ManifestRecord record = Failure(request, "TimedOut", message);
            record.Status = "timed_out";
            return record;
        }
    }

    internal static class ManifestStore
    {
        internal static void Load(string path, IDictionary<string, ManifestRecord> destination)
        {
            if (!File.Exists(path)) return;
            foreach (string line in File.ReadAllLines(path, Encoding.UTF8).Skip(1))
            {
                string[] fields = ContractCsvStore.CsvFields(line);
                if (fields.Length != 15) continue;
                ManifestRecord record = new ManifestRecord { Instrument = fields[0], ContractMonth = int.Parse(fields[1], CultureInfo.InvariantCulture), ContractYear = int.Parse(fields[2], CultureInfo.InvariantCulture), RequestStart = DateTime.ParseExact(fields[3], "yyyy-MM-dd", CultureInfo.InvariantCulture), RequestEnd = DateTime.ParseExact(fields[4], "yyyy-MM-dd", CultureInfo.InvariantCulture), EarliestDate = fields[5], LatestDate = fields[6], RowCount = int.Parse(fields[7], CultureInfo.InvariantCulture), LocalPath = fields[8], FileSize = long.Parse(fields[9], CultureInfo.InvariantCulture), Sha256 = fields[10], ExportTimestamp = fields[11], Status = fields[12], ErrorCode = fields[13], ErrorMessage = fields[14] };
                destination[record.Instrument] = record;
            }
        }

        internal static void Save(string path, IEnumerable<ManifestRecord> records)
        {
            List<string> lines = new List<string> { "instrument,contract_month,contract_year,request_start,request_end,earliest_returned_date,latest_returned_date,row_count,local_path,file_size,sha256,export_timestamp,status,ninjatrader_error_code,error_message" };
            foreach (ManifestRecord record in records.OrderBy(value => value.ContractYear).ThenBy(value => value.ContractMonth))
                lines.Add(string.Join(",", new[] { record.Instrument, record.ContractMonth.ToString(CultureInfo.InvariantCulture), record.ContractYear.ToString(CultureInfo.InvariantCulture), record.RequestStart.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), record.RequestEnd.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), record.EarliestDate, record.LatestDate, record.RowCount.ToString(CultureInfo.InvariantCulture), record.LocalPath, record.FileSize.ToString(CultureInfo.InvariantCulture), record.Sha256, record.ExportTimestamp, record.Status, record.ErrorCode, record.ErrorMessage }.Select(value => "\"" + value.Replace("\"", "\"\"") + "\"")));
            ContractCsvStore.AtomicWrite(path, lines);
        }

        internal static bool HasValidSuccessfulExport(ManifestRecord record, string path)
        {
            return record.Status == "success" && File.Exists(path) && new FileInfo(path).Length == record.FileSize && string.Equals(ComputeSha256(path), record.Sha256, StringComparison.OrdinalIgnoreCase);
        }

        internal static string ComputeSha256(string path)
        {
            using (SHA256 algorithm = SHA256.Create())
            using (FileStream stream = File.OpenRead(path))
                return BitConverter.ToString(algorithm.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
        }
    }

    internal static class CoverageReportStore
    {
        internal static void Write(IEnumerable<ManifestRecord> records)
        {
            List<string> lines = new List<string> { "instrument,contract_month,contract_year,status,earliest_returned_date,latest_returned_date,row_count,coverage_assessment" };
            foreach (ManifestRecord record in records.OrderBy(value => value.ContractYear).ThenBy(value => value.ContractMonth))
            {
                string assessment = record.Status != "success" ? "missing_or_failed" : record.RowCount == 0 ? "zero_rows" : "returned_history_recorded";
                lines.Add(string.Join(",", new[] { record.Instrument, record.ContractMonth.ToString(CultureInfo.InvariantCulture), record.ContractYear.ToString(CultureInfo.InvariantCulture), record.Status, record.EarliestDate, record.LatestDate, record.RowCount.ToString(CultureInfo.InvariantCulture), assessment }.Select(value => "\"" + value.Replace("\"", "\"\"") + "\"")));
            }
            ContractCsvStore.AtomicWrite(Path.Combine(ExportPaths.Root, "data", "manifests", "kinetick_corn_contract_coverage.csv"), lines);
        }
    }

    internal sealed class ExporterStatus
    {
        internal ExporterStatus(string currentContract, int completed, int failed, string log)
        {
            CurrentContract = currentContract; Completed = completed; Failed = failed; Log = log;
        }
        internal string CurrentContract { get; private set; }
        internal int Completed { get; private set; }
        internal int Failed { get; private set; }
        internal string Log { get; private set; }
    }
}
